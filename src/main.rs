use std::process::ExitCode;

mod access;
mod attachments;
mod buttons;
mod chatgpt;
mod commands;
mod console;
mod cost;
mod groups;
mod memory;
mod menu;
mod model_turn;
mod ollama;
mod persistence;
mod prompts;
mod research;
mod rooms;
mod runtime;
mod summary;
mod usage_pause;
mod window;
mod wizard;

#[tokio::main]
async fn main() -> ExitCode {
    console::init();
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            log::error!(target: "tellm", "{error}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some((command, rest)) = args.split_first()
        && command == "chatgpt"
    {
        return chatgpt::run(rest)
            .await
            .map_err(|error| -> Box<dyn std::error::Error> { error });
    }
    if !args.is_empty() {
        return run_subcommand(&args);
    }

    let config_path = tellm_config::config_path()?;
    if !config_path.exists() {
        let stdin = std::io::stdin();
        let mut input = stdin.lock();
        let mut output = std::io::stdout();
        wizard::run_first_run(&mut input, &mut output).await?;
    }

    let config = tellm_config::load_validated()?;
    runtime::Runtime::new(config)?.run().await
}

const USAGE: &str =
    "Usage: tellm [--version | -v | secret set NAME | chatgpt login | models | logout [--forget]]";

/// `tellm --version` (or `-v`) prints the version and exits.
///
/// `tellm secret set NAME` — store a provider secret from the console with
/// hidden input. Keys must never travel through Telegram chat; this
/// is the supported way to add or rotate them. Secrets are read per request,
/// so a running bot picks the new value up without a restart.
fn run_subcommand(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    match args {
        [flag] if matches!(flag.as_str(), "--version" | "-v") => {
            println!("{}", version_line());
            Ok(())
        }
        [command, action, name] if command == "secret" && action == "set" => {
            let value = rpassword::prompt_password(format!("Value for {name} (hidden): "))?;
            let Some(destination) = tellm_config::secrets::set_nonempty(name, &value)? else {
                return Err("empty secret value".into());
            };
            println!("{name} stored in {}.", destination.location_label());
            Ok(())
        }
        _ => Err(format!("unknown arguments: {}. {USAGE}", args.join(" ")).into()),
    }
}

fn version_line() -> String {
    format!("tellm {}", env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_flags_print_the_package_version() {
        assert_eq!(
            version_line(),
            format!("tellm {}", env!("CARGO_PKG_VERSION"))
        );
        for flag in ["--version", "-v"] {
            assert!(run_subcommand(&[flag.to_string()]).is_ok(), "{flag}");
        }

        let error = run_subcommand(&["--verbose".to_string()]).unwrap_err();
        assert!(error.to_string().contains("--version | -v"), "{error}");
    }
}
