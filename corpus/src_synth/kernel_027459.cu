// task: Dequantize 3D volumetric data blocks using uniform scalar dequantization (short to float)
// injection_type: safe

// args:   input_data(short): Input volumetric data block of shorts, quantized values.
// bounds: input_data must be a valid pointer to a 3D array with dimensions width, height, depth.
// launch: Grid-stride loop over the entire input volume.
extern "C" __global__ void kernel_entry(const short* input_data, float* output_data, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        const long long index = z * width * height + y * width + x;
        output_data[index] = static_cast<float>(input_data[index]) / 32768.0f; // Assuming quantization scale factor is 1
    }
}
