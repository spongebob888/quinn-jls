use crate::Duration;

/// Parameters shared by the sender and receiver of one ShadowQUIC FEC direction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FecConfig {
    pub(crate) n: u8,
    pub(crate) k: u8,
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
            flush_timeout,
        })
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
    pub(crate) fn merge(&mut self, config: Self) -> Result<(), FecError> {
        let conflicts = |current: Option<FecConfig>, new| {
            current
                .zip(new)
                .is_some_and(|(current, new)| current != new)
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
}
