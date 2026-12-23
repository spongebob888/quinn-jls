//! Opt-in real native interoperability. Run setup.py, then cargo test -p jls-test
//! --features fec-interop fec_interop -- --ignored --nocapture --test-threads=1.
//! Stock and compatibility-patched results are intentionally distinct.
use anyhow::{Context as _, Result, bail, ensure};
use bytes::Bytes;
use quinn::{AsyncUdpSocket, FecConfig, FecScheme, Runtime, UdpSender};
use quinn_udp::{RecvMeta, Transmit};
use std::{
    collections::VecDeque,
    io::{self, IoSliceMut},
    net::SocketAddr,
    path::{Path, PathBuf},
    pin::Pin,
    process::Stdio,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    process::{Child, Command},
    time::{sleep, timeout},
};

const ALPN: &[u8] = b"quinn-fec-04";
const CHUNK: usize = 800;
const TOTAL: usize = CHUNK * 4;
#[derive(Default, Debug)]
struct Loss {
    observations: VecDeque<(Bytes, bool, bool)>,
    remaining: usize,
    dropped: usize,
    repairs_remaining: usize,
    repairs_dropped: usize,
}
#[derive(Debug)]
struct LossSocket {
    inner: Box<dyn AsyncUdpSocket>,
    loss: Arc<Mutex<Loss>>,
}
#[derive(Debug)]
struct LossSender {
    inner: Pin<Box<dyn UdpSender>>,
    loss: Arc<Mutex<Loss>>,
}
impl UdpSender for LossSender {
    fn poll_send(
        self: Pin<&mut Self>,
        tx: &Transmit<'_>,
        cx: &mut Context<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        assert!(
            tx.segment_size.is_none(),
            "source-only loss requires GSO disabled"
        );
        let mut loss = this.loss.lock().unwrap();
        if let Some(index) = loss
            .observations
            .iter()
            .position(|(bytes, _, _)| bytes.as_ref() == tx.contents)
        {
            let (_, source, repair) = loss.observations.remove(index).unwrap();
            if source && !repair && loss.remaining != 0 {
                loss.remaining -= 1;
                loss.dropped += 1;
                // Successful UDP send after protocol accounting, never ciphertext guessing.
                return Poll::Ready(Ok(()));
            }
            if repair && loss.repairs_remaining != 0 {
                loss.repairs_remaining -= 1;
                loss.repairs_dropped += 1;
                return Poll::Ready(Ok(()));
            }
        }
        drop(loss);
        this.inner.as_mut().poll_send(tx, cx)
    }
}
impl AsyncUdpSocket for LossSocket {
    fn create_sender(&self) -> Pin<Box<dyn UdpSender>> {
        Box::pin(LossSender {
            inner: self.inner.create_sender(),
            loss: self.loss.clone(),
        })
    }
    fn poll_recv(
        &mut self,
        cx: &mut Context<'_>,
        bufs: &mut [IoSliceMut<'_>],
        meta: &mut [RecvMeta],
    ) -> Poll<io::Result<usize>> {
        self.inner.poll_recv(cx, bufs, meta)
    }
    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }
    fn max_receive_segments(&self) -> usize {
        self.inner.max_receive_segments()
    }
    fn may_fragment(&self) -> bool {
        self.inner.may_fragment()
    }
}
fn native(profile: &str) -> Result<PathBuf> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../target/fec-native/peer-{profile}"));
    ensure!(
        path.is_file(),
        "native setup required: python3 jls-test/xquic/setup.py (missing {})",
        path.display()
    );
    Ok(path)
}
async fn ready(path: &Path, child: &mut Child) -> Result<u16> {
    timeout(Duration::from_secs(4), async {
        loop {
            if let Ok(value) = tokio::fs::read_to_string(path).await {
                return Ok(value.trim().parse()?);
            }
            if let Some(status) = child.try_wait()? {
                bail!("native peer exited before readiness: {status}");
            }
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("native peer readiness deadline")?
}
fn transport(
    scheme: FecScheme,
    loss: &Arc<Mutex<Loss>>,
    stock: bool,
) -> Arc<quinn::TransportConfig> {
    let mut transport = quinn::TransportConfig::default();
    transport.enable_segmentation_offload(false);
    transport.mtu_discovery_config(None);
    let mut fec = FecConfig::default();
    fec.encoder_schemes(&[scheme])
        .decoder_schemes(&[scheme])
        .source_symbols(4)
        .repair_symbols(2);
    // Decoder-only stock baseline: Quinn never sends coded data to a legacy peer.
    if stock {
        fec.encoder_schemes(&[]);
    }
    transport.fec_config(Some(fec));
    let loss = loss.clone();
    transport.fec_packet_observer(Arc::new(move |bytes, source, repair| {
        let mut loss = loss.lock().unwrap();
        if loss.observations.len() == 64 {
            loss.observations.pop_front();
        }
        loss.observations
            .push_back((Bytes::copy_from_slice(bytes), source, repair));
    }));
    Arc::new(transport)
}
async fn case(
    profile: &str,
    scheme: FecScheme,
    quinn_server: bool,
    quinn_sends: bool,
    stream: bool,
    insufficient: bool,
    repair_loss: bool,
) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let certificate = rcgen::generate_simple_self_signed(vec!["localhost".into()])?;
    let cert_path = dir.path().join("cert.pem");
    let key_path = dir.path().join("key.pem");
    std::fs::write(&cert_path, certificate.cert.pem())?;
    std::fs::write(&key_path, certificate.signing_key.serialize_pem())?;
    let cert = certificate.cert.der().clone();
    let key = rustls::pki_types::PrivatePkcs8KeyDer::from(certificate.signing_key.serialize_der());
    let stock = profile == "stock";
    let losses = if stock {
        0
    } else if insufficient {
        if scheme == FecScheme::Xor { 2 } else { 3 }
    } else if scheme == FecScheme::Xor {
        1
    } else {
        2
    };
    let repair_losses = if repair_loss {
        if scheme == FecScheme::Xor { 1 } else { 2 }
    } else {
        0
    };
    let loss = Arc::new(Mutex::new(Loss {
        remaining: if quinn_sends { losses } else { 0 },
        repairs_remaining: if quinn_sends { repair_losses } else { 0 },
        ..Loss::default()
    }));
    // Stock client offers FEC but disables it without Quinn's legacy version.
    // Stock server advertises unsolicited capabilities even without an offer;
    // use its ordinary-QUIC configuration for that role, without protocol patches.
    let config = transport(scheme, &loss, stock);
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut tls = rustls::ServerConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()?
        .with_no_client_auth()
        .with_single_cert(vec![cert.clone()], key.into())?;
    tls.alpn_protocols = vec![ALPN.to_vec()];
    let mut server_config = quinn::ServerConfig::with_crypto(Arc::new(
        quinn::crypto::rustls::QuicServerConfig::try_from(tls)?,
    ));
    server_config.transport_config(config.clone());
    let socket = std::net::UdpSocket::bind("127.0.0.1:0")?;
    socket.set_nonblocking(true)?;
    let runtime = Arc::new(quinn::TokioRuntime);
    let wrapper = LossSocket {
        inner: runtime.wrap_udp_socket(socket)?,
        loss: loss.clone(),
    };
    let endpoint = quinn::Endpoint::new_with_abstract_socket(
        quinn::EndpointConfig::default(),
        quinn_server.then_some(server_config),
        Box::new(wrapper),
        runtime,
    )?;
    let mut roots = rustls::RootCertStore::empty();
    roots.add(cert)?;
    let mut tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth();
    tls.alpn_protocols = vec![ALPN.to_vec()];
    let mut client = quinn::ClientConfig::new(Arc::new(
        quinn::crypto::rustls::QuicClientConfig::try_from(tls)?,
    ));
    client.transport_config(config);
    endpoint.set_default_client_config(client);
    let ready_path = dir.path().join("ready");
    let result_path = dir.path().join("result.json");
    let stderr_path = dir.path().join("stderr");
    let stderr = std::fs::File::create(&stderr_path)?;
    let mut child = Command::new(native(profile)?)
        .arg(if quinn_server { "client" } else { "server" })
        .arg(
            if quinn_server {
                endpoint.local_addr()?.port()
            } else {
                0
            }
            .to_string(),
        )
        .arg(&cert_path)
        .arg(&key_path)
        .arg(
            if stock && !quinn_server {
                0
            } else {
                scheme as u8
            }
            .to_string(),
        )
        .arg(if quinn_sends { "0" } else { "1" })
        .arg(if stream { "stream" } else { "datagram" })
        .arg(if quinn_sends { 0 } else { losses }.to_string())
        .arg(if quinn_sends { 0 } else { repair_losses }.to_string())
        .arg(&ready_path)
        .arg(&result_path)
        .stdout(Stdio::null())
        .stderr(Stdio::from(stderr))
        .kill_on_drop(true)
        .spawn()?;
    let port = ready(&ready_path, &mut child).await?;
    let connection = timeout(Duration::from_secs(4), async {
        if quinn_server {
            Ok(endpoint
                .accept()
                .await
                .context("no native connection")?
                .await?)
        } else {
            Ok::<_, anyhow::Error>(
                endpoint
                    .connect(([127, 0, 0, 1], port).into(), "localhost")?
                    .await?,
            )
        }
    })
    .await
    .context("handshake deadline")??;
    let transfer = async {
        if quinn_sends {
            sleep(Duration::from_millis(100)).await;
            if stream {
                let mut send = connection.open_uni().await?;
                for block in 0..4 {
                    let data: Vec<u8> = (block * CHUNK..(block + 1) * CHUNK)
                        .map(|i| (i % 251) as u8)
                        .collect();
                    send.write_all(&data).await?;
                    sleep(Duration::from_millis(20)).await;
                }
                send.finish()?;
            } else {
                for index in 0..4 {
                    let mut data: Vec<u8> = (0..CHUNK).map(|i| (index + i) as u8).collect();
                    data[0] = index as u8;
                    connection.send_datagram(Bytes::from(data))?;
                    sleep(Duration::from_millis(20)).await;
                }
            }
        } else if stream {
            let mut recv = connection.accept_uni().await?;
            let data = recv.read_to_end(TOTAL).await?;
            ensure!(
                data == (0..TOTAL).map(|i| (i % 251) as u8).collect::<Vec<_>>(),
                "recovered stream content mismatch"
            );
        } else {
            let expected = if insufficient || repair_loss {
                4 - losses
            } else {
                4
            };
            let mut seen = 0u8;
            for _ in 0..expected {
                let data = connection.read_datagram().await?;
                ensure!(data.len() == CHUNK && data[0] < 4, "invalid datagram");
                let index = data[0];
                ensure!(seen & (1 << index) == 0, "duplicate datagram");
                seen |= 1 << index;
                ensure!(
                    data[1..]
                        .iter()
                        .enumerate()
                        .all(|(i, &x)| x == index.wrapping_add((i + 1) as u8)),
                    "datagram content mismatch"
                );
            }
            ensure!(
                timeout(Duration::from_millis(200), connection.read_datagram())
                    .await
                    .is_err(),
                "unexpected or duplicate datagram"
            );
        }
        Ok::<_, anyhow::Error>(())
    };
    let transfer_result = timeout(Duration::from_secs(2), transfer)
        .await
        .context("application transfer deadline")?;
    let status = timeout(Duration::from_secs(4), child.wait())
        .await
        .context("native process deadline")??;
    let stderr = std::fs::read_to_string(stderr_path)?;
    let result: serde_json::Value = serde_json::from_slice(
        &std::fs::read(result_path)
            .with_context(|| format!("native result missing: {status}: {stderr}"))?,
    )?;
    let stats = connection.stats().fec;
    println!(
        "profile={profile} scheme={scheme:?} quinn_server={quinn_server} quinn_sends={quinn_sends} stream={stream} insufficient={insufficient} repair_loss={repair_loss} status={status} native={result} quinn={stats:?}"
    );
    ensure!(
        status.success(),
        "native peer failed ({status}): {result}: {stderr}"
    );
    transfer_result?;
    ensure!(
        result["handshake"] == 1 && result["bad"] == 0,
        "native validation failed"
    );
    if quinn_sends {
        ensure!(
            loss.lock().unwrap().dropped == losses,
            "source-only loss did not trigger"
        );
        ensure!(
            loss.lock().unwrap().repairs_dropped == repair_losses,
            "repair-only loss did not trigger"
        );
        let expected = if !stream && (insufficient || repair_loss) {
            (4 - losses) * CHUNK
        } else {
            TOTAL
        };
        ensure!(
            result["received"] == expected,
            "native received incomplete application content"
        );
        if !stock && !insufficient && !repair_loss && !stream {
            ensure!(
                result["recovered"].as_u64().unwrap_or(0) >= losses as u64,
                "native did not recover"
            );
        }
    } else {
        ensure!(
            result["dropped"] == losses,
            "native source-only loss did not trigger"
        );
        ensure!(
            result["repair_dropped"] == repair_losses,
            "native repair-only loss did not trigger"
        );
        if !stock && !insufficient && !repair_loss && !stream {
            ensure!(stats.recovered >= losses as u64, "Quinn did not recover");
        }
    }
    if repair_loss && !stream {
        ensure!(
            result["recovered"] == 0 && stats.recovered == 0,
            "recovery occurred without repairs"
        );
    }
    if stock {
        ensure!(
            result["encoder"] == 0
                && result["decoder"] == 0
                && result["sources"] == 0
                && result["repairs"] == 0,
            "stock FEC unexpectedly enabled"
        );
        ensure!(
            stats.sources_tx == 0 && stats.recovered == 0,
            "stock baseline unexpectedly used FEC"
        );
    }
    endpoint.close(0u32.into(), b"done");
    Ok(())
}
#[tokio::test]
#[ignore = "requires pinned native peers; run jls-test/xquic/setup.py"]
async fn stock_quic_without_legacy_fec() -> Result<()> {
    for server in [false, true] {
        for send in [false, true] {
            for stream in [false, true] {
                case("stock", FecScheme::Xor, server, send, stream, false, false).await?;
            }
        }
    }
    Ok(())
}
async fn matrix(scheme: FecScheme) -> Result<()> {
    let mut failures = Vec::new();
    for server in [false, true] {
        for send in [false, true] {
            for stream in [false, true] {
                for insufficient in [false, true] {
                    if let Err(error) =
                        case("patched", scheme, server, send, stream, insufficient, false).await
                    {
                        failures.push(format!("server={server} send={send} stream={stream} insufficient={insufficient}: {error:#}"));
                    }
                }
            }
        }
    }
    for server in [false, true] {
        for send in [false, true] {
            for stream in [false, true] {
                if let Err(error) = case("patched", scheme, server, send, stream, false, true).await
                {
                    failures.push(format!(
                        "repair loss server={server} send={send} stream={stream}: {error:#}"
                    ));
                }
            }
        }
    }
    ensure!(
        failures.is_empty(),
        "native matrix failures:\n{}",
        failures.join("\n")
    );
    Ok(())
}
#[tokio::test]
#[ignore = "requires pinned native peers; run jls-test/xquic/setup.py"]
async fn patched_xor_both_roles_and_directions() -> Result<()> {
    matrix(FecScheme::Xor).await
}
#[tokio::test]
#[ignore = "requires pinned native peers; run jls-test/xquic/setup.py"]
async fn patched_rs_both_roles_and_directions() -> Result<()> {
    matrix(FecScheme::ReedSolomon).await
}
#[test]
#[ignore = "requires pinned native peers; run jls-test/xquic/setup.py"]
fn independent_xquic_c_vectors() -> Result<()> {
    let output = std::process::Command::new(native("stock")?)
        .arg("vectors")
        .output()?;
    ensure!(output.status.success(), "C vectors failed");
    let text = String::from_utf8(output.stdout)?;
    println!("independent pinned xquic vectors:\n{text}");
    ensure!(
        text == "27 28 18 20\n28 27 20 18\n100b722b96\n09207c47c3\n7d737b000b\n",
        "C coding vectors differ"
    );
    Ok(())
}

#[test]
#[ignore = "requires pinned native peers; run jls-test/xquic/setup.py"]
fn native_capability_validation() -> Result<()> {
    fn parameter(id: u32, value: &[u8]) -> Vec<u8> {
        let mut out = (id | 0x80000000).to_be_bytes().to_vec();
        out.push(value.len() as u8);
        out.extend_from_slice(value);
        out
    }
    let encode = parameter(0xfece01, &[1, 11]);
    let decode = parameter(0xfecd02, &[1, 11]);
    let size = parameter(0xfecb02, &[4]);
    let valid = [encode.clone(), decode.clone(), size.clone()].concat();
    let parse = |profile: &str, bytes: &[u8]| -> Result<serde_json::Value> {
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let output = std::process::Command::new(native(profile)?)
            .args(["params", &hex])
            .output()?;
        ensure!(output.status.success(), "native parameter decoder failed");
        Ok(serde_json::from_slice(&output.stdout)?)
    };
    ensure!(
        parse("stock", &valid)?["version"] == 0,
        "stock accepted absent legacy version"
    );
    for bytes in [&valid, &decode] {
        let result = parse("patched", bytes)?;
        ensure!(
            result["ret"] == 0 && result["version"] == 2,
            "valid draft capabilities rejected: {result}"
        );
    }
    // Unknown IDs are consumed, never selected or promoted to a version.
    let unknown = parse("patched", &parameter(0xfecd02, &[1, 63]))?;
    ensure!(
        unknown["ret"] == 0 && unknown["version"] == 0,
        "unknown scheme selected"
    );
    let unsupported = [valid.clone(), parameter(0xfec001, &[])].concat();
    let result = parse("patched", &unsupported)?;
    ensure!(
        result["ret"] == 0 && result["version"] == 0,
        "unsupported explicit version reinterpreted"
    );
    let malformed = [
        [valid.clone(), encode.clone()].concat(),
        [valid.clone(), decode.clone()].concat(),
        [valid.clone(), size.clone()].concat(),
        [encode.clone(), decode.clone()].concat(),
        [decode.clone(), parameter(0xfecb02, &[0])].concat(),
        [decode.clone(), parameter(0xfecb02, &[49])].concat(),
        [decode.clone(), parameter(0xfecb02, &[4, 0])].concat(),
        parameter(0xfece01, &[1]),
        parameter(0xfecd02, &[1, 11, 0]),
        [valid, parameter(0xfec001, &[]), parameter(0xfec002, &[])].concat(),
    ];
    for bytes in malformed {
        let result = parse("patched", &bytes)?;
        ensure!(
            result["ret"].as_i64().unwrap_or(0) < 0,
            "malformed capabilities accepted: {result}"
        );
    }
    Ok(())
}
