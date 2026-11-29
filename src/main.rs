use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct ArchiveResponse {
    daily: DailyWeather,
}

#[derive(Debug, Deserialize)]
struct DailyWeather {
    time: Vec<String>,
    temperature_2m_max: Vec<Option<f64>>
}

#[tokio::main]
async fn main() -> Result<()> {
    let url: &str = "https://archive-api.open-meteo.com/v1/archive";

    let response: ArchiveResponse = reqwest::Client::new()
        .get(url)
        .query(&[
            ("latitude", "40.76"),
            ("longitude", "-111.89"),
            ("start_date", "2024-01-01"),
            ("end_date", "2024-12-31"),
            ("daily", "temperature_2m_max"),
            ("timezone", "America/Denver"),
        ])
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("Failed to parse historical weather response")?;

    for (date, temperature) in response
        .daily
        .time
        .iter()
        .zip(response.daily.temperature_2m_max.iter())
    {
        if let Some(temp) = temperature {
            println!("{date}: {temp:.1} °C");
        }
    }

    Ok(())
}
