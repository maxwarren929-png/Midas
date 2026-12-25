//! Renders a dispatch as one HTML file with no external requests.

use crate::campaign::Dispatch;
use anyhow::{Result, ensure};

const PAGE: &str = include_str!("observatory.html");
const SLOT: &str = "/*DISPATCH*/null";

pub fn render(dispatch: &Dispatch) -> Result<String> {
    ensure!(
        PAGE.matches(SLOT).count() == 1,
        "the observatory page must have exactly one data slot"
    );
    // `</` would end the script element early.
    let data = serde_json::to_string(dispatch)?.replace("</", "<\\/");
    Ok(PAGE.replace(SLOT, &data))
}
