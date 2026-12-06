// task: Perform in-place 2D IFFT column-wise pass for float2
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* data, int width, int height) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float2* rowData = &data[row * width];
    float2 value = rowData[col];

    // Perform column-wise IFFT
    for (int i = 1; i < width; ++i) {
        int index = (col + i * row) % width;
        if (index >= width) continue;

        float2 otherValue = data[index];
        rowData[index].x += value.x * cosf(2.0f * M_PI * i / width);
        rowData[index].y -= value.y * sinf(2.0f * M_PI * i / width);

        value.x += otherValue.x * cosf(2.0f * M_PI * i / width);
        value.y -= otherValue.y * sinf(2.0f * M_PI * i / width);
    }

    rowData[col] = value;
}
