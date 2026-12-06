// task: Image histogram equalization (int8, CDF lookup)
// injection_type: war_data_race

// args:   inputImage: int8_t* - Input image data, histogramSize: int - Size of the histogram, cdfLookupTable: float* - CDF lookup table for equalization
// bounds: None
// launch: 1 block, grid size must match the number of unique values in the input image (e.g., 256 for int8_t)
extern "C" __global__ void kernel_entry(int8_t* inputImage, int histogramSize, float* cdfLookupTable) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= histogramSize) return;

    // Apply the CDF lookup to the input image value and store it back
    int8_t* outputImage = (int8_t*)(inputImage); // Assuming the output is in the same memory location as input for simplicity

    // Access the CDF lookup table
    float cdfValue = cdfLookupTable[idx];

    outputImage[idx] = static_cast<int8_t>(cdfValue * 255.0f);
}
