// task: Compute Canny edge detection (non-maximum suppression) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: output edge map, gradientMagnitude: gradient magnitude image, gradientX: gradient X image, gradientY: gradient Y image, thresholdHigh: high threshold for hysteresis, thresholdLow: low threshold for hysteresis
// bounds: input and output images are of size width x height, gradientMagnitude is same size as input/output, gradientX and gradientY are same size as input/output
// launch: at least 1 block with enough threads to cover the entire image

extern "C" __global__ void kernel_entry(const float* input, float* output, const float* gradientMagnitude, const float* gradientX, const float* gradientY, float thresholdHigh, float thresholdLow) {
    int width = 256; // assumed grid size
    int height = 256; // assumed block size
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = y * width + x;

    float mag = gradientMagnitude[idx];
    __syncthreads(); // Missing barrier
    if (mag < thresholdLow) {
        output[idx] = 0.0f;
        return;
    }

    float gx = gradientX[idx];
    float gy = gradientY[idx];

    float angle = atan2(gy, gx);
    int direction = static_cast<int>((angle / M_PI + 1.5) * 4.0f) % 8;

    int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    int dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};

    for (int i = 0; i < 8; ++i) {
        int nx = x + dx[i];
        int ny = y + dy[i];

        if (nx >= width || ny >= height) {
            continue;
        }

        long long nidx = ny * width + nx;

        float neighborMag = gradientMagnitude[nidx];
        if (neighborMag > mag) {
            output[idx] = 0.0f;
            return;
        }
    }

    output[idx] = 255.0f;
}
