// task: Optical flow (Horn-Schunck, float images, iterative)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_u: input image u component, in_v: input image v component, out_u: output image u component, out_v: output image v component, du: du component of optical flow, dv: dv component of optical flow, dt: time step, lambda: regularization parameter
// bounds: in_u and in_v have dimensions width x height, du and dv are the same size, out_u and out_v are the same size
// launch: 1D block with blockDim.x threads, gridDim.x blocks

extern "C" __global__ void kernel_entry(const float* in_u, const float* in_v, float* du, float* dv, float* dt, float lambda) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int width = 16; // Assuming a fixed image width for simplicity
    int height = 16; // Assuming a fixed image height for simplicity

    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float dx_u = 0.0f, dy_u = 0.0f;
    float dx_v = 0.0f, dy_v = 0.0f;

    if (x > 0) dx_u += in_u[(y * width + x - 1)];
    if (x < width - 1) dx_u += in_u[(y * width + x + 1)];
    if (y > 0) dy_u += in_u[((y - 1) * width + x)];
    if (y < height - 1) dy_u += in_u[((y + 1) * width + x)];

    if (x > 0) dx_v += in_v[(y * width + x - 1)];
    if (x < width - 1) dx_v += in_v[(y * width + x + 1)];
    if (y > 0) dy_v += in_v[((y - 1) * width + x)];
    if (y < height - 1) dy_v += in_v[((y + 1) * width + x)];

    dx_u /= 2.0f;
    dy_u /= 2.0f;
    dx_v /= 2.0f;
    dy_v /= 2.0f;

    float du_new = (dx_u * du[(y * width + x)] + dy_u * dv[(y * width + x)] - dt[idx]) / (lambda + dx_u * dx_u + dy_u * dy_u);
    float dv_new = (dx_v * du[(y * width + x)] + dy_v * dv[(y * width + x)] - dt[idx]) / (lambda + dx_v * dx_v + dy_v * dy_v);

    du[(y * width + x)] = du_new;
    dv[(y * width + x)] = dv_new;
}
