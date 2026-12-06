// task: Bilateral filter 3x3 (float, L2 cache hints)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input image data, output: Output image data, width: Image width, height: Image height, radius: Filter radius
// bounds: width > 0, height > 0, radius >= 0, radius <= min(width, height) / 2
// launch: width * height threads in a grid of (width / blockDim.x + 1) x (height / blockDim.y + 1)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int radius)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    float weightSum = 0.0f;
    const float* inputRow;

    for (int i = -radius; i <= radius; ++i)
    {
        int yy = y + i;
        if (yy < 0 || yy >= height) continue;

        inputRow = &input[yy * width];

        for (int j = -radius; j <= radius; ++j)
        {
            int xx = x + j;
            if (xx < 0 || xx >= width) continue;

            float diff = inputRow[xx] - input[y * width + x];
            float weight = exp(-diff * diff / (2.0f * radius * radius));
            sum += inputRow[xx] * weight;
            weightSum += weight;
        }
    }

    output[y * width + x + 1] = sum / weightSum; // Out-of-bounds write
}
