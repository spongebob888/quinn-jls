/* Opt-in raw QUIC peer. Private loss observation is separate from compatibility.
 * Usage: peer ROLE PORT CERT KEY SCHEME SEND MODE LOSS REPAIR_LOSS READY RESULT
 * ROLE=server/client, SCHEME=8/11, SEND=0/1, MODE=datagram/stream.
 */
#include <xquic/xquic.h>
#include <xquic/xqc_errno.h>
#include "src/transport/xqc_conn.h"
#include "src/transport/xqc_fec.h"
#include "src/transport/fec_schemes/xqc_reed_solomon.h"
#include <event2/event.h>
#include <openssl/pem.h>
#include <openssl/x509.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <signal.h>
#include <execinfo.h>

#define ALPN "quinn-fec-04"
#define CHUNK 800
#define TOTAL (4 * CHUNK)
static struct {
    struct event_base *base;
    struct event *engine_timer, *send_timer;
    xqc_engine_t *engine;
    xqc_connection_t *conn;
    xqc_stream_t *stream;
    xqc_cid_t cid;
    struct sockaddr_in local;
    int fd, sender, stream_mode, handshake, closed, bad, sent, received;
    int loss, repair_loss, dropped, repair_dropped;
    unsigned sources, repairs, recovered, encoder, decoder;
    unsigned char data[TOTAL];
    unsigned seen;
    X509 *trusted;
    const char *result;
} ctx;
static struct { unsigned char bytes[2048]; size_t len; int source, repair; } observed[64];
static unsigned observation_index;

static uint64_t now_us(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return (uint64_t)tv.tv_sec * 1000000 + tv.tv_usec;
}
/* PRIVATE TEST ONLY: classify plaintext, retain exact encrypted identity. */
void quinn_fec_test_observe(const unsigned char *bytes, size_t len, int source, int repair) {
    if (len > sizeof(observed[0].bytes)) { ctx.bad = 1; return; }
    unsigned i = observation_index++ % 64;
    memcpy(observed[i].bytes, bytes, len); observed[i].len = len;
    observed[i].source = source; observed[i].repair = repair;
    ctx.sources += source; ctx.repairs += repair;
}
static ssize_t write_socket(const unsigned char *bytes, size_t len,
    const struct sockaddr *peer, socklen_t peer_len, void *user) {
    for (unsigned i = 0; i < 64; i++) {
        if (observed[i].len != len || memcmp(observed[i].bytes, bytes, len)) continue;
        int source = observed[i].source, repair = observed[i].repair;
        observed[i].len = 0;
        /* Report successful send: protocol in-flight accounting remains real. */
        if (source && !repair && ctx.dropped < ctx.loss) { ctx.dropped++; return len; }
        if (repair && ctx.repair_dropped < ctx.repair_loss) { ctx.repair_dropped++; return len; }
        break;
    }
    ssize_t n = sendto(ctx.fd, bytes, len, 0, peer, peer_len);
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return XQC_SOCKET_EAGAIN;
    return n;
}
static void engine_tick(evutil_socket_t fd, short events, void *user) {
    xqc_engine_main_logic(ctx.engine);
}
static void set_timer(xqc_usec_t delay, void *user) {
    struct timeval tv = {delay / 1000000, delay % 1000000};
    evtimer_add(ctx.engine_timer, &tv);
}
static int accept_conn(xqc_engine_t *engine, xqc_connection_t *conn,
    const xqc_cid_t *cid, void *user) {
    xqc_conn_set_transport_user_data(conn, &ctx); return 0;
}
static int create_conn(xqc_connection_t *conn, const xqc_cid_t *cid, void *user, void *proto) {
    ctx.conn = conn; ctx.cid = *cid;
    xqc_conn_set_transport_user_data(conn, &ctx);
    xqc_datagram_set_user_data(conn, &ctx); return 0;
}
static int close_conn(xqc_connection_t *conn, const xqc_cid_t *cid, void *user, void *proto) {
    ctx.closed = 1;
    if (conn->fec_ctl) ctx.recovered = conn->fec_ctl->fec_recover_pkt_cnt;
    ctx.conn = NULL; ctx.stream = NULL; return 0;
}
static void handshake(xqc_connection_t *conn, void *user, void *proto) {
    ctx.conn = conn; ctx.handshake = 1;
    ctx.encoder = conn->conn_settings.fec_params.fec_encoder_scheme;
    ctx.decoder = conn->conn_settings.fec_params.fec_decoder_scheme;
    xqc_datagram_set_user_data(conn, &ctx);
    struct timeval tv = {0, 100000}; evtimer_add(ctx.send_timer, &tv);
}
static int verify(const unsigned char *certs[], const size_t lengths[], size_t count, void *user) {
    if (!count || !ctx.trusted) return -1;
    const unsigned char *p = certs[0];
    X509 *leaf = d2i_X509(NULL, &p, lengths[0]);
    int valid = leaf && X509_cmp(leaf, ctx.trusted) == 0;
    X509_free(leaf); return valid ? 0 : -1;
}
static void receive_datagram(xqc_connection_t *conn, void *user, const void *data, size_t len, uint64_t ts) {
    const unsigned char *p = data;
    if (len != CHUNK || p[0] >= 4) { ctx.bad = 1; return; }
    unsigned index = p[0];
    if (ctx.seen & (1u << index)) { ctx.bad = 1; return; }
    for (unsigned i = 1; i < CHUNK; i++) if (p[i] != (unsigned char)(index + i)) ctx.bad = 1;
    ctx.seen |= 1u << index; ctx.received += len;
    memcpy(ctx.data + index * CHUNK, data, len);
}
static void writable_datagram(xqc_connection_t *conn, void *user) {}
static int lost_datagram(xqc_connection_t *conn, uint64_t id, void *user) { return 0; }
static int create_stream(xqc_stream_t *stream, void *user) {
    xqc_stream_set_user_data(stream, &ctx); return 0;
}
static int close_stream(xqc_stream_t *stream, void *user) { if (ctx.stream == stream) ctx.stream = NULL; return 0; }
static int write_stream(xqc_stream_t *stream, void *user) { return 0; }
static int read_stream(xqc_stream_t *stream, void *user) {
    unsigned char data[4096]; uint8_t fin = 0; ssize_t n;
    while ((n = xqc_stream_recv(stream, data, sizeof(data), &fin)) > 0) {
        if (ctx.received + n > TOTAL) { ctx.bad = 1; return -1; }
        for (int i = 0; i < n; i++) if (data[i] != (unsigned char)((ctx.received + i) % 251)) ctx.bad = 1;
        memcpy(ctx.data + ctx.received, data, n); ctx.received += n;
    }
    return n == -XQC_EAGAIN || n == 0 ? 0 : -1;
}
static void send_tick(evutil_socket_t fd, short events, void *user) {
    if (!ctx.conn || !ctx.sender || ctx.sent == 4) return;
    unsigned char data[CHUNK];
    for (unsigned i = 0; i < CHUNK; i++) data[i] = ctx.stream_mode ? (ctx.sent * CHUNK + i) % 251 : ctx.sent + i;
    if (!ctx.stream_mode) data[0] = ctx.sent;
    if (ctx.stream_mode) {
        if (!ctx.stream) ctx.stream = xqc_stream_create_with_direction(ctx.conn, XQC_STREAM_UNI, &ctx);
        if (!ctx.stream) { ctx.bad = 1; return; }
        ssize_t n = xqc_stream_send(ctx.stream, data, CHUNK, ctx.sent == 3);
        if (n != CHUNK && n != -XQC_EAGAIN) { ctx.bad = 1; return; }
        if (n == CHUNK) ctx.sent++;
    } else {
        uint64_t id;
        int ret = xqc_datagram_send(ctx.conn, data, CHUNK, &id, XQC_DATA_QOS_NORMAL);
        if (ret == XQC_OK) ctx.sent++;
        else if (ret != -XQC_EAGAIN) { fprintf(stderr, "datagram_send: %d\n", ret); ctx.bad = 1; return; }
    }
    xqc_engine_main_logic(ctx.engine);
    struct timeval tv = {0, 20000}; evtimer_add(ctx.send_timer, &tv);
}
static void receive_socket(evutil_socket_t fd, short events, void *user) {
    unsigned char data[65536]; struct sockaddr_storage peer; socklen_t plen; ssize_t n;
    for (;;) {
        plen = sizeof(peer); n = recvfrom(fd, data, sizeof(data), 0, (struct sockaddr *)&peer, &plen);
        if (n < 0) break;
        xqc_engine_packet_process(ctx.engine, data, n, (struct sockaddr *)&ctx.local, sizeof(ctx.local),
            (struct sockaddr *)&peer, plen, now_us(), &ctx);
    }
    xqc_engine_finish_recv(ctx.engine);
}
static void deadline(evutil_socket_t fd, short events, void *user) { event_base_loopbreak(ctx.base); }
static void log_error(xqc_log_level_t level, const void *buf, size_t len, void *user) {
    if (level <= XQC_LOG_ERROR) fwrite(buf, 1, len, stderr);
}
static int vectors(void) {
    unsigned char gm[XQC_RSM_COL * 2][XQC_RSM_COL] = {{0}};
    xqc_build_generator_matrix(4, 6, gm);
    for (int row = 4; row < 6; row++) {
        for (int col = 0; col < 4; col++) printf("%u%c", gm[row][col], col == 3 ? '\n' : ' ');
    }
    unsigned char a[5] = "hello", b[5] = {'b','y','e',0,0}, c[5] = "world", d[5] = {0};
    unsigned char *in[4] = {a,b,c,d}, r0[5] = {0}, r1[5] = {0}, *out[2] = {r0,r1};
    if (xqc_rs_code_symbols(gm + 4, in, 4, out, 2, 5) != XQC_OK) return 1;
    for (int row = 0; row < 2; row++) { for (int i = 0; i < 5; i++) printf("%02x", out[row][i]); puts(""); }
    for (int i = 0; i < 5; i++) printf("%02x", a[i]^b[i]^c[i]^d[i]); puts("");
    return 0;
}
/* Exercise the actual pinned parameter decoder without a TLS handshake. */
static int params(const char *hex) {
    unsigned char input[4096]; size_t len = strlen(hex);
    if (len % 2 || len / 2 > sizeof(input)) return 2;
    for (size_t i = 0; i < len / 2; i++) {
        unsigned value;
        if (sscanf(hex + 2 * i, "%2x", &value) != 1) return 2;
        input[i] = value;
    }
    xqc_transport_params_t tp = {0};
    int ret = xqc_decode_transport_params(&tp, XQC_TP_TYPE_CLIENT_HELLO, input, len / 2);
    printf("{\"ret\":%d,\"version\":%d,\"encoder\":%d,\"decoder\":%d}\n",
        ret, tp.fec_version, tp.fec_encoder_schemes_num, tp.fec_decoder_schemes_num);
    return 0;
}
static void crash(int sig) {
    void *frames[32]; int n = backtrace(frames, 32);
    backtrace_symbols_fd(frames, n, STDERR_FILENO);
    _Exit(128 + sig);
}
int main(int argc, char **argv) {
    signal(SIGABRT, crash);
    if (argc == 2 && !strcmp(argv[1], "vectors")) return vectors();
    if (argc == 3 && !strcmp(argv[1], "params")) return params(argv[2]);
    if (argc != 12) { fprintf(stderr, "invalid peer arguments\n"); return 2; }
    int server = !strcmp(argv[1], "server"), port = atoi(argv[2]), scheme = atoi(argv[5]);
    ctx.sender = atoi(argv[6]); ctx.stream_mode = !strcmp(argv[7], "stream");
    ctx.loss = atoi(argv[8]); ctx.repair_loss = atoi(argv[9]); ctx.result = argv[11];
    FILE *certificate = fopen(argv[3], "r");
    if (!certificate) return 2;
    ctx.trusted = PEM_read_X509(certificate, NULL, NULL, NULL); fclose(certificate);
    if (!ctx.trusted) return 2;
    ctx.fd = socket(AF_INET, SOCK_DGRAM, 0); fcntl(ctx.fd, F_SETFL, O_NONBLOCK);
    ctx.local.sin_family = AF_INET; ctx.local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ctx.local.sin_port = htons(server ? port : 0);
    if (bind(ctx.fd, (struct sockaddr *)&ctx.local, sizeof(ctx.local))) return 2;
    socklen_t local_len = sizeof(ctx.local); getsockname(ctx.fd, (struct sockaddr *)&ctx.local, &local_len);
    ctx.base = event_base_new();
    ctx.engine_timer = evtimer_new(ctx.base, engine_tick, NULL);
    ctx.send_timer = evtimer_new(ctx.base, send_tick, NULL);
    xqc_config_t config; xqc_engine_get_default_config(&config, server ? XQC_ENGINE_SERVER : XQC_ENGINE_CLIENT);
    config.sendmmsg_on = 0; config.cfg_log_level = XQC_LOG_ERROR;
    xqc_engine_ssl_config_t tls = {0}; tls.cert_file = argv[3]; tls.private_key_file = argv[4];
    xqc_engine_callback_t callbacks = { .set_event_timer = set_timer, .log_callbacks = {.xqc_log_write_err = log_error} };
    xqc_transport_callbacks_t transport = { .server_accept = accept_conn, .write_socket = write_socket,
        .conn_send_packet_before_accept = write_socket, .cert_verify_cb = verify };
    ctx.engine = xqc_engine_create(server ? XQC_ENGINE_SERVER : XQC_ENGINE_CLIENT, &config, &tls, &callbacks, &transport, &ctx);
    if (!ctx.engine) return 2;
    xqc_app_proto_callbacks_t app = { .conn_cbs = { .conn_create_notify = create_conn, .conn_close_notify = close_conn,
        .conn_handshake_finished = handshake }, .stream_cbs = { .stream_create_notify = create_stream,
        .stream_read_notify = read_stream, .stream_write_notify = write_stream, .stream_close_notify = close_stream },
        .dgram_cbs = { .datagram_read_notify = receive_datagram, .datagram_write_notify = writable_datagram,
        .datagram_lost_notify = lost_datagram } };
    /* xquic owns and frees the optional ALPN context; callbacks use ctx directly. */
    if (xqc_engine_register_alpn(ctx.engine, ALPN, strlen(ALPN), &app, NULL)) return 2;
    xqc_conn_settings_t settings = {0}; settings.proto_version = XQC_VERSION_V1;
    settings.cong_ctrl_callback = xqc_cubic_cb; settings.pacing_on = 1;
    settings.max_datagram_frame_size = 65535; settings.idle_time_out = 10000; settings.init_idle_time_out = 10000;
    settings.enable_encode_fec = settings.enable_decode_fec = scheme != 0; settings.disable_send_mmsg = 1;
    settings.fec_params.fec_encoder_schemes_num = settings.fec_params.fec_decoder_schemes_num = 1;
    settings.fec_params.fec_encoder_schemes[0] = settings.fec_params.fec_decoder_schemes[0] = scheme;
    settings.fec_params.fec_max_symbol_num_per_block = 4; settings.fec_params.fec_max_window_size = 32;
    settings.fec_params.fec_code_rate = scheme == 11 ? 0.25 : 0.5;
    settings.fec_params.fec_protected_frames = XQC_FRAME_BIT_STREAM | XQC_FRAME_BIT_DATAGRAM;
    if (server) xqc_server_set_conn_settings(ctx.engine, &settings);
    struct event *read_event = event_new(ctx.base, ctx.fd, EV_READ | EV_PERSIST, receive_socket, NULL);
    event_add(read_event, NULL);
    if (!server) {
        struct sockaddr_in peer = ctx.local; peer.sin_port = htons(port);
        xqc_conn_ssl_config_t client_tls = { .cert_verify_flag = XQC_TLS_CERT_FLAG_NEED_VERIFY | XQC_TLS_CERT_FLAG_ALLOW_SELF_SIGNED };
        const xqc_cid_t *cid = xqc_connect(ctx.engine, &settings, NULL, 0, "localhost", 0,
            &client_tls, (struct sockaddr *)&peer, sizeof(peer), ALPN, &ctx);
        if (!cid) return 2;
        ctx.cid = *cid;
    }
    FILE *ready = fopen(argv[10], "w"); if (!ready) return 2;
    fprintf(ready, "%u\n", ntohs(ctx.local.sin_port)); fclose(ready);
    struct event *stop = evtimer_new(ctx.base, deadline, NULL); struct timeval limit = {3, 0}; evtimer_add(stop, &limit);
    event_base_dispatch(ctx.base);
    if (ctx.conn && ctx.conn->fec_ctl) ctx.recovered = ctx.conn->fec_ctl->fec_recover_pkt_cnt;
    FILE *result = fopen(ctx.result, "w"); if (!result) return 2;
    fprintf(result, "{\"handshake\":%d,\"bad\":%d,\"received\":%d,\"seen\":%u,\"sent\":%d,"
        "\"sources\":%u,\"repairs\":%u,\"recovered\":%u,\"encoder\":%u,\"decoder\":%u,\"dropped\":%d,\"repair_dropped\":%d}\n",
        ctx.handshake, ctx.bad, ctx.received, ctx.seen, ctx.sent, ctx.sources, ctx.repairs, ctx.recovered,
        ctx.encoder, ctx.decoder, ctx.dropped, ctx.repair_dropped);
    fclose(result);
    xqc_engine_destroy(ctx.engine); event_free(read_event); event_free(stop); event_free(ctx.send_timer);
    event_free(ctx.engine_timer); event_base_free(ctx.base); close(ctx.fd); X509_free(ctx.trusted);
    return ctx.handshake && !ctx.bad ? 0 : 1;
}
