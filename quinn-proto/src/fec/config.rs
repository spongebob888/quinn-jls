#[cfg(any(test, feature = "__test-fec"))]
use std::sync::Arc;

use crate::{ClientConfig, Duration, ServerConfig};

#[cfg(any(test, feature = "__test-fec"))]
pub(crate) type PacketObserver = Arc<dyn Fn(&[u8], bool, bool) + Send + Sync>;

/// Configuration for one ShadowQUIC FEC direction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FecConfig {
    pub(crate) n: u8,
    pub(crate) k: u8,
    r: Option<u8>,
    pub(crate) flush_timeout: Duration,
}

impl FecConfig {
    /// Configure systematic RS(N, K) with `1 <= K < N <= 255`.
    /// A zero timeout seals each block immediately.
    pub fn new(n: u8, k: u8, flush_timeout: Duration) -> Result<Self, FecError> {
        if k == 0 || k >= n {
            return Err(FecError::InvalidParameters);
        }
        Ok(Self {
            n,
            k,
            r: None,
            flush_timeout,
        })
    }

    /// Set the transmit repair symbol count for a full block.
    ///
    /// `Some(r)` requires `1 <= r <= N - K`; `None` restores the default `N - K`.
    /// For a shortened block with `k_eff` sources, the count is `k_eff * r / K`
    /// rounded up. This setting has no effect on reception.
    pub fn with_repair_symbols(mut self, r: Option<u8>) -> Result<Self, FecError> {
        if r.is_some_and(|r| r == 0 || r > self.n - self.k) {
            return Err(FecError::InvalidRepairCount);
        }
        self.r = r;
        Ok(self)
    }

    pub(super) fn repair_count(self, k_eff: usize) -> usize {
        let r = self.r.unwrap_or(self.n - self.k);
        (k_eff * usize::from(r)).div_ceil(usize::from(self.k))
    }

    pub(super) fn lifetime(self) -> Duration {
        self.flush_timeout.max(Duration::from_secs(1))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DirectionalConfig {
    pub(crate) tx: Option<FecConfig>,
    pub(crate) rx: Option<FecConfig>,
}

impl DirectionalConfig {
    pub(super) fn is_empty(self) -> bool {
        self.tx.is_none() && self.rx.is_none()
    }

    pub(crate) fn merge(&mut self, config: Self) -> Result<(), FecError> {
        let conflicts = |current: Option<FecConfig>, new: Option<FecConfig>| {
            current.zip(new).is_some_and(|(current, new)| {
                current.n != new.n
                    || current.k != new.k
                    || current.flush_timeout != new.flush_timeout
            })
        };
        if conflicts(self.tx, config.tx) || conflicts(self.rx, config.rx) {
            return Err(FecError::AlreadyConfigured);
        }
        self.tx = config.tx.or(self.tx);
        self.rx = config.rx.or(self.rx);
        Ok(())
    }
}

/// Failure to configure or activate ShadowQUIC FEC.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FecError {
    /// The Reed–Solomon dimensions are invalid.
    #[error("FEC requires 1 <= K < N <= 255")]
    InvalidParameters,
    /// The connection does not have established 1-RTT keys.
    #[error("FEC requires an established 1-RTT connection")]
    NotEstablished,
    /// The parameters conflict with those previously used in this direction.
    #[error("FEC parameters cannot change after activation in the same direction")]
    AlreadyConfigured,
    /// The transmit repair symbol count for a full block is out of range.
    #[error("FEC repair count must be between 1 and N - K")]
    InvalidRepairCount,
}

impl ServerConfig {
    /// Set the same initial ShadowQUIC FEC configuration for both directions.
    ///
    /// See [`Self::initial_fec_transmit`] and [`Self::initial_fec_receive`] for activation
    /// requirements and how to configure the directions separately.
    pub fn initial_fec(&mut self, config: Option<FecConfig>) -> &mut Self {
        self.initial_fec_transmit(config)
            .initial_fec_receive(config)
    }

    /// Automatically enable ShadowQUIC FEC transmission once 1-RTT is established and, if
    /// enabled, JLS authentication has succeeded. Defaults to `None`.
    ///
    /// This is not negotiated. The peer must be preconfigured to receive using the same
    /// parameters; otherwise it may close the connection on receiving FEC frames.
    pub fn initial_fec_transmit(&mut self, config: Option<FecConfig>) -> &mut Self {
        self.initial_fec.tx = config;
        self
    }

    /// Automatically arm ShadowQUIC FEC reception once 1-RTT is established and, if enabled,
    /// JLS authentication has succeeded. Defaults to `None`.
    ///
    /// This is not negotiated. The peer must use the same parameters when transmitting FEC.
    pub fn initial_fec_receive(&mut self, config: Option<FecConfig>) -> &mut Self {
        self.initial_fec.rx = config;
        self
    }
}

impl ClientConfig {
    /// Set the same initial ShadowQUIC FEC configuration for both directions.
    ///
    /// See [`Self::initial_fec_transmit`] and [`Self::initial_fec_receive`] for activation
    /// requirements and how to configure the directions separately.
    pub fn initial_fec(&mut self, config: Option<FecConfig>) -> &mut Self {
        self.initial_fec_transmit(config)
            .initial_fec_receive(config)
    }

    /// Automatically enable ShadowQUIC FEC transmission once 1-RTT is established and, if
    /// enabled, JLS authentication has succeeded. Defaults to `None`.
    ///
    /// This is not negotiated. The peer must be preconfigured to receive using the same
    /// parameters; otherwise it may close the connection on receiving FEC frames.
    pub fn initial_fec_transmit(&mut self, config: Option<FecConfig>) -> &mut Self {
        self.initial_fec.tx = config;
        self
    }

    /// Automatically arm ShadowQUIC FEC reception once 1-RTT is established and, if enabled,
    /// JLS authentication has succeeded. Defaults to `None`.
    ///
    /// This is not negotiated. The peer must use the same parameters when transmitting FEC.
    pub fn initial_fec_receive(&mut self, config: Option<FecConfig>) -> &mut Self {
        self.initial_fec.rx = config;
        self
    }
}

#[cfg(any(test, feature = "__test-fec"))]
impl crate::TransportConfig {
    /// Private test instrumentation: encrypted packet identity and plaintext source/repair classification.
    #[doc(hidden)]
    pub fn fec_packet_observer(&mut self, observer: PacketObserver) -> &mut Self {
        self.fec_packet_observer = Some(observer);
        self
    }
}
