// task: Re-project 2D `float` climate data from Lambert Conformal to Lat/Lon grid.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* input_data - input 2D climate data in Lambert Conformal projection
//         float* output_data - output 2D climate data in Lat/Lon projection
//         int width - width of the input/output grids
//         int height - height of the input/output grids
//         float center_lat - latitude of the grid center
//         float center_lon - longitude of the grid center
//         float false_easting - false easting of the Lambert Conformal projection
//         float false_northing - false northing of the Lambert Conformal projection
//         float scale_factor - scale factor of the Lambert Conformal projection
// bounds: width > 0, height > 0, center_lat, center_lon within valid latitude/longitude range
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height,
                                        float center_lat, float center_lon, float false_easting,
                                        float false_northing, float scale_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Re-project from Lambert Conformal to Lat/Lon
    float easting = input_data[y * width + x] - false_easting;
    float northing = input_data[height * width + y * width + x] - false_northing;

    float a = scale_factor / (2.0f * 3.14159265358979323846);
    float e = sqrt(1.0f - a * a);
    float n = northing / a;
    float alpha = atan(exp(n)) - e * sin(atan(exp(n)));

    float cos_alpha = cos(alpha);
    float sin_alpha = sin(alpha);

    float lambda_0 = center_lon * 3.14159265358979323846 / 180.0f;
    float e_easting = easting + width * false_easting;

    float delta_lambda = (e_easting - false_easting) / (a * cos_alpha);
    float lambda = lambda_0 + delta_lambda;

    float phi = asin(sin_alpha * sin(lambda_0) + cos_alpha * cos(lambda));
    float lon = lambda * 180.0f / 3.14159265358979323846;
    float lat = phi * 180.0f / 3.14159265358979323846;

    output_data[y * width + x] = lon;
    output_data[height * width + y * width + x] = lat;
}
