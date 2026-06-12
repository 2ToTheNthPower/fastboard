use fastboard::{loader, server, store};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "fastboard — a fast TensorBoard\n\n\
         USAGE: fastboard [--logdir] <LOGDIR> [--port PORT] [--host HOST]\n\n\
         OPTIONS:\n\
           --logdir <DIR>   Directory containing tfevents files (also accepted positionally)\n\
           --port <PORT>    Port to listen on (default 6006)\n\
           --host <HOST>    Bind address (default 127.0.0.1)"
    );
    std::process::exit(2);
}

struct Args {
    logdir: PathBuf,
    port: u16,
    host: String,
}

fn parse_args() -> Args {
    let mut logdir: Option<PathBuf> = None;
    let mut port = 6006u16;
    let mut host = "127.0.0.1".to_string();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--logdir" | "-l" => logdir = Some(PathBuf::from(it.next().unwrap_or_else(|| usage()))),
            "--port" | "-p" => {
                port = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            "--host" => host = it.next().unwrap_or_else(|| usage()),
            "--help" | "-h" => usage(),
            other if !other.starts_with('-') && logdir.is_none() => {
                logdir = Some(PathBuf::from(other))
            }
            _ => usage(),
        }
    }
    let logdir = logdir.unwrap_or_else(|| usage());
    if !logdir.is_dir() {
        eprintln!("fastboard: logdir {:?} is not a directory", logdir);
        std::process::exit(1);
    }
    Args { logdir, port, host }
}

fn main() {
    let args = parse_args();
    let store = Arc::new(store::Store::default());

    let t0 = Instant::now();
    let mut loader = loader::Loader::new(args.logdir.clone(), store.clone());
    let events = loader.initial_load();
    {
        let runs = store.runs.read().unwrap();
        let n_scalars: usize = runs.values().map(|r| r.scalars.len()).sum();
        let n_points: usize = runs
            .values()
            .flat_map(|r| r.scalars.values())
            .map(|s| s.points.len())
            .sum();
        eprintln!(
            "fastboard: loaded {} runs / {} events ({} scalar series, {} points) in {:.2?}",
            runs.len(),
            events,
            n_scalars,
            n_points,
            t0.elapsed()
        );
    }
    std::thread::spawn(move || loader.run_forever());

    let app = server::router(store);
    let addr = format!("{}:{}", args.host, args.port);
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| {
                eprintln!("fastboard: failed to bind {addr}: {e}");
                std::process::exit(1);
            });
        eprintln!("fastboard: serving on http://{addr}/");
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .unwrap();
    });
}
