use std::ffi::{CString, c_char, c_int, c_void};
use std::marker::PhantomData;
use std::ptr::{null, null_mut};
use std::rc::Rc;

const CUDA_SOURCE: &str = concat!(include_str!("draw.cu"), "\0");
pub const VOCABULARY: usize = 1024;
const THREADS: u32 = 256;
const CUDA_ERROR_INVALID_VALUE: c_int = 1;

type Handle = *mut c_void;

#[link(name = "nvrtc64_130_0", kind = "raw-dylib")]
unsafe extern "system" {
    fn nvrtcCreateProgram(
        program: *mut Handle,
        source: *const c_char,
        name: *const c_char,
        headers: c_int,
        sources: *const *const c_char,
        names: *const *const c_char,
    ) -> c_int;
    fn nvrtcCompileProgram(program: Handle, count: c_int, options: *const *const c_char) -> c_int;
    fn nvrtcGetProgramLogSize(program: Handle, size: *mut usize) -> c_int;
    fn nvrtcGetProgramLog(program: Handle, log: *mut c_char) -> c_int;
    fn nvrtcGetCUBINSize(program: Handle, size: *mut usize) -> c_int;
    fn nvrtcGetCUBIN(program: Handle, data: *mut c_char) -> c_int;
    fn nvrtcDestroyProgram(program: *mut Handle) -> c_int;
    fn nvrtcGetNumSupportedArchs(count: *mut c_int) -> c_int;
    fn nvrtcGetSupportedArchs(archs: *mut c_int) -> c_int;
}

#[link(name = "nvcuda", kind = "raw-dylib")]
unsafe extern "system" {
    fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> c_int;
    fn cuCtxGetDevice(device: *mut c_int) -> c_int;
    fn cuDeviceGetAttribute(value: *mut c_int, attribute: c_int, device: c_int) -> c_int;
    fn cuModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char) -> c_int;
    fn cuModuleUnload(module: Handle) -> c_int;
    fn cuLaunchKernel(
        function: Handle,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared: u32,
        stream: Handle,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> c_int;
}

#[derive(Debug)]
pub struct Failure {
    pub api: &'static str,
    pub code: c_int,
    pub diagnostic: Option<String>,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{} failed ({})", self.api, self.code)?;
        if let Some(diagnostic) = &self.diagnostic {
            write!(formatter, "\n{diagnostic}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Failure {}

fn check(api: &'static str, code: c_int) -> Result<(), Failure> {
    if code == 0 {
        Ok(())
    } else {
        Err(Failure {
            api,
            code,
            diagnostic: None,
        })
    }
}

struct Program(Handle);

impl Drop for Program {
    fn drop(&mut self) {
        unsafe { nvrtcDestroyProgram(&mut self.0) };
    }
}

pub struct GuardedDraw {
    module: Handle,
    function: Handle,
    _context_bound: PhantomData<Rc<()>>,
}

pub struct DrawRequest {
    // Device addresses in the current context. Zero noise skips writing noise.
    pub values: u64,
    pub selected: u64,
    pub near_tie: u64,
    pub noise: u64,
    pub rows: u32,
    pub legacy_batch: u32,
    pub first_path: u32,
    pub base_seed: u64,
    pub draw_index: u32,
    pub near_tie_margin: f32,
    pub logits: bool,
}

impl GuardedDraw {
    /// The target CUDA context must be current on this thread.
    pub fn load() -> Result<Self, Failure> {
        let (mut device, mut major, mut minor, mut count) = (0, 0, 0, 0);
        check("cuCtxGetDevice", unsafe { cuCtxGetDevice(&mut device) })?;
        check("cuDeviceGetAttribute major", unsafe {
            cuDeviceGetAttribute(&mut major, 75, device)
        })?;
        check("cuDeviceGetAttribute minor", unsafe {
            cuDeviceGetAttribute(&mut minor, 76, device)
        })?;
        check("nvrtcGetNumSupportedArchs", unsafe {
            nvrtcGetNumSupportedArchs(&mut count)
        })?;
        let mut supported = vec![0; count as usize];
        check("nvrtcGetSupportedArchs", unsafe {
            nvrtcGetSupportedArchs(supported.as_mut_ptr())
        })?;
        let architecture = major * 10 + minor;
        if !supported.contains(&architecture) {
            return Err(Failure {
                api: "NVRTC does not support the detected GPU architecture",
                code: CUDA_ERROR_INVALID_VALUE,
                diagnostic: Some(format!(
                    "Detected SM {architecture}, supported: {supported:?}"
                )),
            });
        }
        let target = CString::new(format!("--gpu-architecture=sm_{architecture}")).unwrap();
        let mut handle = null_mut();
        check("nvrtcCreateProgram", unsafe {
            nvrtcCreateProgram(
                &mut handle,
                CUDA_SOURCE.as_ptr().cast(),
                c"kronos_draw.cu".as_ptr(),
                0,
                null(),
                null(),
            )
        })?;
        let program = Program(handle);
        let options = [target.as_ptr(), c"--std=c++17".as_ptr()];
        let status =
            unsafe { nvrtcCompileProgram(program.0, options.len() as c_int, options.as_ptr()) };
        if status != 0 {
            let mut size = 0;
            let diagnostic = unsafe {
                if nvrtcGetProgramLogSize(program.0, &mut size) == 0 && size > 0 {
                    let mut log = vec![0u8; size];
                    if nvrtcGetProgramLog(program.0, log.as_mut_ptr().cast()) == 0 {
                        Some(
                            String::from_utf8_lossy(&log)
                                .trim_end_matches('\0')
                                .to_owned(),
                        )
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            return Err(Failure {
                api: "nvrtcCompileProgram",
                code: status,
                diagnostic,
            });
        }
        let mut size = 0;
        check("nvrtcGetCUBINSize", unsafe {
            nvrtcGetCUBINSize(program.0, &mut size)
        })?;
        let mut cubin = vec![0u8; size];
        check("nvrtcGetCUBIN", unsafe {
            nvrtcGetCUBIN(program.0, cubin.as_mut_ptr().cast())
        })?;
        let mut draw = Self {
            module: null_mut(),
            function: null_mut(),
            _context_bound: PhantomData,
        };
        check("cuModuleLoadData", unsafe {
            cuModuleLoadData(&mut draw.module, cubin.as_ptr().cast())
        })?;
        check("cuModuleGetFunction", unsafe {
            cuModuleGetFunction(
                &mut draw.function,
                draw.module,
                c"kronos_guarded_draw".as_ptr(),
            )
        })?;
        Ok(draw)
    }

    /// The CUDA context used at load must still be current. The contiguous
    /// rows x 1024 float32 input, rows int64 selections, rows byte mask, and
    /// optional rows x 1024 float32 noise output must be live and disjoint
    /// device buffers throughout asynchronous execution on this stream.
    pub unsafe fn launch(&self, request: &DrawRequest, stream: Handle) -> Result<(), Failure> {
        if request.values == 0
            || request.selected == 0
            || request.near_tie == 0
            || request.rows == 0
            || request.first_path >= 1024
            || request.rows > 1024 - request.first_path
            || !matches!(request.legacy_batch, 8 | 16 | 32)
            || request.draw_index >= 30
            || !(0.0..1.0).contains(&request.near_tie_margin)
        {
            return check("invalid guarded draw request", CUDA_ERROR_INVALID_VALUE);
        }
        let logits = c_int::from(request.logits);
        let mut params = [
            (&request.values as *const u64).cast_mut().cast(),
            (&request.selected as *const u64).cast_mut().cast(),
            (&request.near_tie as *const u64).cast_mut().cast(),
            (&request.noise as *const u64).cast_mut().cast(),
            (&request.base_seed as *const u64).cast_mut().cast(),
            (&request.draw_index as *const u32).cast_mut().cast(),
            (&request.legacy_batch as *const u32).cast_mut().cast(),
            (&request.first_path as *const u32).cast_mut().cast(),
            (&request.near_tie_margin as *const f32).cast_mut().cast(),
            (&logits as *const c_int).cast_mut().cast(),
        ];
        check("cuLaunchKernel", unsafe {
            cuLaunchKernel(
                self.function,
                request.rows,
                1,
                1,
                THREADS,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                null_mut(),
            )
        })
    }
}

impl Drop for GuardedDraw {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe { cuModuleUnload(self.module) };
        }
    }
}

// The following bridge allows running the exact parity fixture against the
// pinned PyTorch build. Native Rust consumers use GuardedDraw directly.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kronos_draw_load(out: *mut Handle) -> c_int {
    if out.is_null() {
        return CUDA_ERROR_INVALID_VALUE;
    }
    match GuardedDraw::load() {
        Ok(module) => {
            unsafe { *out = Box::into_raw(Box::new(module)).cast() };
            0
        }
        Err(error) => {
            eprintln!("{error}");
            error.code
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kronos_draw_launch(
    module: Handle,
    values: u64,
    selected: u64,
    near_tie: u64,
    noise: u64,
    rows: u32,
    legacy_batch: u32,
    first_path: u32,
    base_seed: u64,
    draw_index: u32,
    near_tie_margin: f32,
    logits: c_int,
    stream: Handle,
) -> c_int {
    if module.is_null() {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let draw = unsafe { &*module.cast::<GuardedDraw>() };
    let request = DrawRequest {
        values,
        selected,
        near_tie,
        noise,
        rows,
        legacy_batch,
        first_path,
        base_seed,
        draw_index,
        near_tie_margin,
        logits: logits != 0,
    };
    match unsafe { draw.launch(&request, stream) } {
        Ok(()) => 0,
        Err(error) => error.code,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kronos_draw_destroy(module: Handle) {
    if !module.is_null() {
        drop(unsafe { Box::from_raw(module.cast::<GuardedDraw>()) });
    }
}
