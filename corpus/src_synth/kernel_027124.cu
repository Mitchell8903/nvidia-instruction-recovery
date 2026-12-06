// task: Embed `half` watermark adaptively using a Gabor filter bank response.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input (input image), width (width of input image), height (height of input image), watermarks (array of watermarks), num_watermarks (number of watermarks)
// bounds: input dimensions are positive, number of watermarks is non-negative
// launch: grid-stride loop over pixels, shared memory for Gabor filter coefficients

__device__ float gabor_filter(float x, float y, float sigma, float theta, float lambda, float gamma, float psi) {
    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);
    float exponents = -0.5f * ((powf((x * cos_theta + y * sin_theta) / sigma, 2.0f) + powf((-x * sin_theta + y * cos_theta) / (sigma * gamma), 2.0f)) / lambda);
    return expf(exponents) * cosf(2.0f * M_PI * x / lambda + psi);
}

extern "C" __global__ void kernel_entry(char* input, int width, int height, char* watermarks, int num_watermarks, float* gabor_coeffs) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    __shared__ float shared_gabor[16];

    int gabor_index = threadIdx.y * blockDim.x + threadIdx.x;
    if (gabor_index < 16) {
        shared_gabor[gabor_index] = gabor_coeffs[gabor_index];
    }
    __syncthreads();

    float response = 0.0f;
    for (int i = 0; i < num_watermarks; ++i) {
        char* watermark = watermarks + i * width * height;
        float x = static_cast<float>(col - width / 2);
        float y = static_cast<float>(row - height / 2);

        response += gabor_filter(x, y, shared_gabor[0], shared_gabor[1], shared_gabor[2], shared_gabor[3], shared_gabor[4]);
    }

    input[row * width + col] = static_cast<char>(input[row * width + col] + static_cast<int>(response));
}
