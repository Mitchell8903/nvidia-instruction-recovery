// task: Evaluate diffuse material with texture lookups (float).
// injection_type: safe

// args:   float* output, float* texCoords, float* textureData, int width, int height
// bounds: width > 0, height > 0
// launch: (gridSizeX, gridSizeY), (blockSizeX, blockSizeY)

extern "C" __global__ void kernel_entry(float* output, float* texCoords, float* textureData, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float u = texCoords[x + y * width];
    float v = texCoords[(x + 1) % width + y * width];
    float w = texCoords[x + (y + 1) % height * width];

    // Perform texture lookup using u, v, and w
    float result = u * textureData[0] + v * textureData[1] + w * textureData[2];

    output[x + y * width] = result;
}
