fn main() {
    // macOS: find the dylibs copied next to the program (WebGPU's Dawn), as Windows and
    // Linux do for their DLLs and shared objects.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
    }
}
