// task: Update `double` cloud optical depth from liquid water path.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   opd_in: input optical depth array, opd_out: output optical depth array, lw_path: liquid water path array
// bounds: opd_in and opd_out must have the same dimensions. lw_path must have the same dimensions as opd_in.
// launch: 1D grid with block size of 256

extern "C" __global__ void kernel_entry(double* opd_in, double* opd_out, double* lw_path, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        const int x = static_cast<int>(idx % width);
        const int y = static_cast<int>(idx / width);

        // Update optical depth based on liquid water path
        opd_out[idx] = opd_in[idx] + lw_path[idx + 1]; // oob_read vulnerability
    }
}
