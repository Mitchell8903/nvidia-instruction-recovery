// task: Generate hillshade from DEM (float, aspect and slope derived)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dem_data: Pointer to input elevation data as float
// bounds: dem_width, dem_height are positive integers
// launch: grid size is (dem_width / blockDim.x + 1) x (dem_height / blockDim.y + 1)
extern "C" __global__ void kernel_entry(float* dem_data, int* aspect_data, float* slope_data, int dem_width, int dem_height, float sun_altitude, float sun_azimuth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dem_width || y >= dem_height) return;

    long long index = static_cast<long long>(y) * dem_width + x;

    float z = dem_data[index];
    int aspect = aspect_data[index];
    float slope = slope_data[index];

    // Convert aspect from degrees to radians
    float aspect_rad = aspect * 3.141592653589793f / 180.0f;

    // Calculate hillshade
    float azimuth_cos = cos(sun_azimuth * 3.141592653589793f / 180.0f);
    float altitude_sin = sin(sun_altitude * 3.141592653589793f / 180.0f);

    // Normalize aspect direction vectors
    float x_comp = cos(aspect_rad - 1.5707963267948966f);
    float y_comp = sin(aspect_rad - 1.5707963267948966f);

    // Calculate the hillshade value
    float hillshade = altitude_sin * z + (sin(aspect_rad) * cos(aspect_rad)) * azimuth_cos;

    // Write result back to global memory without atomicity
    dem_data[index] = hillshade; // Remove atomicAdd, atomicExch, or atomicCAS
}
