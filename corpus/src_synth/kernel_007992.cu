// task: Apply Anisotropic Diffusion (Perona-Malik) step to float image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img_in: input image, img_out: output image, dx2: squared distance in x direction, dy2: squared distance in y direction, dt: time step, Kmax: maximum conductance
// bounds: img_in and img_out are of size (w*h), dx2 and dy2 are of size (w+1)*(h+1)
// launch: 1D grid-stride loop, assuming linearized access to 2D arrays

extern "C" __global__ void kernel_entry(float* img_in, float* img_out, float* dx2, float* dy2, float dt, float Kmax) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int w = (int)sqrt((float)(gridDim.x * blockDim.x));
    if (idx >= w * w) return;

    __shared__ float s_img_in[3][3];
    __shared__ float s_dx2[5];
    __shared__ float s_dy2[5];

    int x = idx % w;
    int y = idx / w;

    // Load data into shared memory
    if (x > 0 && x < w - 1) {
        s_img_in[1][1] = img_in[(y * w + x)];
        s_img_in[0][1] = img_in[((y - 1) * w + x)];
        s_img_in[2][1] = img_in[((y + 1) * w + x)];
    }
    if (x > 0 && y > 0) {
        s_img_in[0][0] = img_in[((y - 1) * w + (x - 1))];
    }
    if (x < w - 1 && y > 0) {
        s_img_in[2][0] = img_in[((y - 1) * w + (x + 1))];
    }

    // Load distance data into shared memory
    if (x == 0) {
        s_dx2[1] = dx2[y * (w + 1)];
        s_dx2[0] = x > 0 ? dx2[(y * (w + 1) - 1)] : 0;
        s_dy2[1] = dy2[y];
        s_dy2[0] = y > 0 ? dy2[(y - 1)] : 0;
    }

    // Move sync thread to before the write phase
    __syncthreads();

    // Apply Perona-Malik diffusion
    float val = s_img_in[1][1];
    float diff_x = (s_img_in[1][1] - s_img_in[0][1]) / s_dx2[0];
    float diff_y = (s_img_in[1][1] - s_img_in[2][1]) / s_dy2[0];

    float conductance = exp(-sqrt(diff_x * diff_x + diff_y * diff_y));
    if (conductance > Kmax) conductance = Kmax;

    img_out[idx] = val + dt * (diff_x * diff_x + diff_y * diff_y) * conductance;
}
