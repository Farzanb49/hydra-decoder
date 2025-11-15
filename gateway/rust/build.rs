fn main() {
    tonic_build::configure()
        .compile(&["../proto/service.proto"], &["../proto"])
        .unwrap();
    println!("cargo:rerun-if-changed=../proto/service.proto");
}
