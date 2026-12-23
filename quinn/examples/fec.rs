//! Local fixed-block FEC DATAGRAM transfer with a trusted ephemeral certificate.
//! Run `cargo run -p quinn --example fec -- xor` (or `rs`).
//! Draft-04 wire framework; xquic-compatible symbol/key conventions are not an RFC.
use anyhow::{Result, ensure};
use bytes::Bytes;
use quinn::{FecConfig, FecScheme};
use std::{sync::Arc, time::Duration};

#[tokio::main]
async fn main() -> Result<()> {
    let scheme = match std::env::args().nth(1).as_deref() {
        None | Some("rs") => FecScheme::ReedSolomon,
        Some("xor") => FecScheme::Xor,
        _ => anyhow::bail!("expected xor or rs"),
    };
    let mut fec = FecConfig::default();
    fec.encoder_schemes(&[scheme])
        .decoder_schemes(&[scheme])
        .source_symbols(4);
    let mut transport = quinn::TransportConfig::default();
    transport.fec_config(Some(fec));
    let transport = Arc::new(transport);
    let certificate = rcgen::generate_simple_self_signed(vec!["localhost".into()])?;
    let cert = certificate.cert.der().clone();
    let key = rustls::pki_types::PrivatePkcs8KeyDer::from(certificate.signing_key.serialize_der());
    let mut config = quinn::ServerConfig::with_single_cert(vec![cert.clone()], key.into())?;
    config.transport_config(transport.clone());
    let server = quinn::Endpoint::server(config, "127.0.0.1:0".parse()?)?;
    let mut roots = rustls::RootCertStore::empty();
    roots.add(cert)?;
    let mut config = quinn::ClientConfig::with_root_certificates(Arc::new(roots))?;
    config.transport_config(transport);
    let mut client = quinn::Endpoint::client("127.0.0.1:0".parse()?)?;
    client.set_default_client_config(config);
    let connecting = client.connect(server.local_addr()?, "localhost")?;
    let (sent, received) =
        tokio::try_join!(async { Ok::<_, anyhow::Error>(connecting.await?) }, async {
            Ok::<_, anyhow::Error>(
                server
                    .accept()
                    .await
                    .ok_or_else(|| anyhow::anyhow!("server closed"))?
                    .await?,
            )
        })?;
    tokio::time::timeout(Duration::from_secs(5), async {
        for index in 0..4 {
            let data = Bytes::from(format!("protected datagram {index}"));
            sent.send_datagram(data.clone())?;
            ensure!(received.read_datagram().await? == data, "content mismatch");
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    println!(
        "{scheme:?}: sender={:?}, receiver={:?}",
        sent.stats().fec,
        received.stats().fec
    );
    client.close(0u32.into(), b"done");
    server.close(0u32.into(), b"done");
    Ok(())
}
