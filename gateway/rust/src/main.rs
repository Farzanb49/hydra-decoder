use std::pin::Pin;
use async_stream::try_stream;
use axum::{routing::get, Router};
use prometheus::{Encoder, TextEncoder, IntCounter, register_int_counter};
use tonic::{transport::Server, Request, Response, Status};
use tonic::codegen::futures_core::Stream;
use hydra::generate_service_server::{GenerateService, GenerateServiceServer};
use hydra::{GenerateRequest, GenerateToken};

pub mod hydra { include!(concat!(env!("OUT_DIR"), "/hydra.rs")); }

static REQUESTS_TOTAL: once_cell::sync::Lazy<IntCounter> =
    once_cell::sync::Lazy::new(|| register_int_counter!("requests_total", "Total requests").unwrap());

#[derive(Default)]
pub struct MySvc {}

type GenStream = Pin<Box<dyn Stream<Item = Result<GenerateToken, Status>> + Send + 'static>>;

#[tonic::async_trait]
impl GenerateService for MySvc {
    type GenerateStream = GenStream;

    async fn generate(&self, request: Request<GenerateRequest>) -> Result<Response<Self::GenerateStream>, Status> {
        REQUESTS_TOTAL.inc();
        let req = request.into_inner();
        // Forward to Ray Serve HTTP endpoints for now (simple prototype).
        let backend = if req.backend.is_empty() { "torch" } else { &req.backend };
        let tokens = req.tokens.clone();
        let client = reqwest::Client::new();
        let url = match backend {
            "jax" => "http://127.0.0.1:8000/generate/jax",
            _ => "http://127.0.0.1:8000/generate/torch",
        };
        let body = serde_json::json!({ "tokens": tokens });
        let resp: serde_json::Value = client.post(url).json(&body).send().await
            .map_err(|e| Status::internal(format!("backend error: {e}")))?.json().await
            .map_err(|e| Status::internal(format!("json error: {e}")))?;

        let indices = resp.get("top_indices").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let probs = resp.get("top_probs").and_then(|v| v.as_array()).cloned().unwrap_or_default();

        let s = try_stream! {
            for (i, p) in indices.into_iter().zip(probs.into_iter()) {
                let id = i.as_i64().unwrap_or(0) as i32;
                let pr = p.as_f64().unwrap_or(0.0) as f32;
                yield GenerateToken { token_id: id, prob: pr };
            }
        };
        Ok(Response::new(Box::pin(s)))
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_env_filter("info").init();

    // Prometheus metrics endpoint
    let app = Router::new().route("/metrics", get(|| async {
        let encoder = TextEncoder::new();
        let metric_families = prometheus::gather();
        let mut buf = Vec::new();
        encoder.encode(&metric_families, &mut buf).unwrap();
        String::from_utf8(buf).unwrap()
    }));

    // gRPC server
    let addr = "0.0.0.0:50051".parse()?;
    let svc = MySvc::default();

    tokio::spawn(async move {
        axum::Server::bind(&"0.0.0.0:9090".parse().unwrap()).serve(app.into_make_service()).await.unwrap();
    });

    println!("gRPC on {addr} and metrics on :9090/metrics");
    Server::builder()
        .add_service(GenerateServiceServer::new(svc))
        .serve(addr)
        .await?;
    Ok(())
}
