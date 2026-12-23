//! Local ShadowQUIC FEC transfer with application-driven activation.
//! Run `cargo run -p quinn --example fec`.
use anyhow::{Result, ensure};
use bytes::Bytes;
use quinn::FecConfig;
use std::{sync::Arc, time::Duration};

#[tokio::main]
async fn main() -> Result<()> {
    let fec = FecConfig::new(6, 4, Duration::from_millis(30))?;
    let certificate = rcgen::generate_simple_self_signed(vec!["localhost".into()])?;
    let cert = certificate.cert.der().clone();
    let key = rustls::pki_types::PrivatePkcs8KeyDer::from(certificate.signing_key.serialize_der());
    let config = quinn::ServerConfig::with_single_cert(vec![cert.clone()], key.into())?;
    let server = quinn::Endpoint::server(config, "127.0.0.1:0".parse()?)?;
    let mut roots = rustls::RootCertStore::empty();
    roots.add(cert)?;
    let config = quinn::ClientConfig::with_root_certificates(Arc::new(roots))?;
    let client = quinn::Endpoint::client("127.0.0.1:0".parse()?)?;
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
        // Example-only readiness token, not a production ShadowQUIC opcode.
        received.arm_fec_receive(fec)?;
        let mut ready = received.open_uni().await?;
        ready.write_all(b"ready").await?;
        ready.finish()?;
        let mut ready = sent.accept_uni().await?;
        ensure!(
            ready.read_to_end(5).await? == b"ready",
            "readiness mismatch"
        );
        sent.enable_fec_transmit(fec)?;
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
        "ShadowQUIC RS: sender={:?}, receiver={:?}",
        sent.stats().fec,
        received.stats().fec
    );
    client.close(0u32.into(), b"done");
    server.close(0u32.into(), b"done");
    Ok(())
}
