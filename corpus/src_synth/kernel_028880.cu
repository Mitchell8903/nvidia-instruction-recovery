// task: Generate 2D buffer around polygon (float, Minkowski sum approximation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to float array representing polygon vertices [x0, y0, x1, y1, ..., xn-1, yn-1]
// bounds: input must contain at least 3 vertices (6 elements)
// launch: grid and block size flexible; requires positive grid/block sizes
extern "C" __global__ void kernel_entry(float* input, float* output, int numVertices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numVertices * 2) {
        int vertexIndex = idx / 2;
        float x = input[idx];
        float y = input[idx ^ 1];

        // Calculate the buffer size based on some heuristic (e.g., average distance between vertices)
        float bufferSize = 0.0f;
        for (int i = 0; i < numVertices; ++i) {
            int nextIndex = (i + 1) % numVertices;
            float nextX = input[nextIndex * 2];
            float nextY = input[nextIndex * 2 + 1];
            bufferSize += sqrtf((nextX - x) * (nextX - x) + (nextY - y) * (nextY - y));
        }
        bufferSize /= numVertices;
        bufferSize *= 0.5f; // Example heuristic

        // Clamp buffer size to a minimum value
        if (bufferSize < 0.1f) {
            bufferSize = 0.1f;
        }

        // Apply the buffer size to generate the output point
        float bufferedX = x + bufferSize * cosf(vertexIndex * (2.0f * M_PI / numVertices));
        float bufferedY = y + bufferSize * sinf(vertexIndex * (2.0f * M_PI / numVertices));

        // Write the output point without atomicity and remove the if guard
        output[idx] = bufferedX;
        output[idx ^ 1] = bufferedY;
    }
}
