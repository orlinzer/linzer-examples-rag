//! Privacy-first local RAG microservice with strict hexagonal Ports & Adapters boundaries.

pub mod adapters;
pub mod api;
pub mod config;
pub mod domain;
pub mod eval;
pub mod ports;
