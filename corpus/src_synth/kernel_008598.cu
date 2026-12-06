// task: YUV to RGB conversion (BT.709, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   yuvData (input YUV data), rgbData (output RGB data)
// bounds: yuvData is width * height * 3 bytes, rgbData is same size as yuvData
// launch: grid-stride loop, block size of 16x16 threads

extern "C" __global__ void kernel_entry(char* yuvData, char* rgbData) {
    const int width = 1920; // Assuming fixed width for simplicity
    const int height = 1080; // Assuming fixed height for simplicity
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int strideYUV = width * 3;
    const int strideRGB = strideYUV;

    if (index < width * height) {
        char y = yuvData[index];
        char u = yuvData[width * 3 + index / 2 + (index % 2 == 0 ? index / 4 : index / 4 + width / 2)];
        char v = yuvData[width * 6 + index / 2 + (index % 2 == 0 ? index / 4 : index / 4 + width / 2)];

        float r = y + 1.370705f * (v - 128);
        float g = y - 0.698001f * (u - 128) - 0.337633f * (v - 128);
        float b = y + 1.732446f * (u - 128);

        r = max(0.0f, min(255.0f, r));
        g = max(0.0f, min(255.0f, g));
        b = max(0.0f, min(255.0f, b));

        rgbData[index * 3 + 1] = (char)r; // Introduce out-of-bounds write
    }
}
