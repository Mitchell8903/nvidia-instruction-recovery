// task: 2D FBP backprojection, float, out-of-place, 1D projection processing per thread
// injection_type: oob_write

// args:   in: input image data, out: output backprojection, proj: projection data, width: image width, height: image height, num_projections: number of projections
// bounds: width > 0, height > 0, num_projections > 0
// launch: gridDim.x = (num_projections + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* in, float* out, const float* proj, int width, int height, int num_projections) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_projections) return;

    for (int y = 0; y < height; ++y) {
        long long globalIdx = idx * width + y;
        float value = proj[idx * height + y];
        out[globalIdx + 1] = value;  // OOB WRITE
    }
}
