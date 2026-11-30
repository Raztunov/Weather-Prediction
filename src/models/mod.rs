//! The models themselves. None of these know about the weather-specific
//! `Sample` type; they just take feature rows and targets.

pub mod forest;
pub mod ridge;
pub mod seasonal;