[[vk::binding(0)]] Texture2D<float4> hdr;
[[vk::binding(1)]] RWTexture2D<float4> outputImage;

float3 tonemap(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[numthreads(8, 8, 1)]
void displayCS(uint3 id : SV_DispatchThreadID) {
    uint w, h;
    outputImage.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    outputImage[id.xy] = float4(pow(tonemap(hdr[id.xy].rgb), 1.0 / 2.2), 1);
}
