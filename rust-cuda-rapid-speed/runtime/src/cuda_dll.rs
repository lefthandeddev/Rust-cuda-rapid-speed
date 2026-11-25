use crate::Result;
use std::path::PathBuf;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(path: *const u16) -> *mut std::ffi::c_void;
}

#[link(name = "nvcuda", kind = "raw-dylib")]
unsafe extern "system" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGetName(name: *mut std::ffi::c_char, len: i32, device: i32) -> i32;
    fn cuDeviceGetAttribute(value: *mut i32, attribute: i32, device: i32) -> i32;
    fn cuCtxGetDevice(device: *mut i32) -> i32;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub free_bytes: usize,
    pub total_bytes: usize,
}

pub fn register_cuda() -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let dll = std::env::var_os("KRONOS_LIBTORCH_DLL_DIR").ok_or("set KRONOS_LIBTORCH_DLL_DIR")?;
    let dll = PathBuf::from(dll).join("torch_cuda.dll");
    let units: Vec<_> = dll.as_os_str().encode_wide().chain([0]).collect();
    if unsafe { LoadLibraryW(units.as_ptr()) }.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

pub fn current_gpu() -> Result<GpuInfo> {
    let mut device = 0;
    let mut name = [0i8; 256];
    let (mut major, mut minor) = (0, 0);
    let (mut free, mut total) = (0, 0);
    if unsafe { cuInit(0) } != 0
        || unsafe { cuCtxGetDevice(&mut device) } != 0
        || unsafe { cuDeviceGetName(name.as_mut_ptr(), name.len() as i32, device) } != 0
        || unsafe { cuDeviceGetAttribute(&mut major, 75, device) } != 0
        || unsafe { cuDeviceGetAttribute(&mut minor, 76, device) } != 0
        || unsafe { cuMemGetInfo_v2(&mut free, &mut total) } != 0
    {
        return Err("could not identify CUDA device 0".into());
    }
    let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_string_lossy();
    if major < 7 || (major == 7 && minor < 5) {
        return Err(format!(
            "CUDA 13 requires a Turing-class or newer GPU; found {name} (SM {major}.{minor})"
        )
        .into());
    }
    Ok(GpuInfo {
        name: name.into_owned(),
        compute_major: major,
        compute_minor: minor,
        free_bytes: free,
        total_bytes: total,
    })
}
