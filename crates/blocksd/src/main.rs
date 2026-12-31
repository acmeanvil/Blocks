//! `blocksd` daemon binary: persistent GPU/CPU analysis service exposing a same-user Unix
//! domain socket (JSON-RPC 2.0) and an authenticated loopback HTTP/1.1 server (for Sprint).
//! All behaviour lives in `blocksd::daemon`, which `blocks serve` calls too.

use blocksd::daemon::{ParsedArgs, parse_args, run, usage};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(ParsedArgs::Help) => println!("{}", usage("blocksd")),
        Ok(ParsedArgs::Run(config)) => std::process::exit(run("blocksd", *config)),
        Err(e) => {
            eprintln!("blocksd: {e}\n\n{}", usage("blocksd"));
            std::process::exit(2);
        }
    }
}
