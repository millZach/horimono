float3 sky(float3 ray, bool includeSun = true) {
    float3 color = lerp(frame.groundLight.rgb, frame.skyLight.rgb, saturate(.5 + .5 * ray.y));
    if (includeSun && dot(ray, frame.sun.xyz) > cos(frame.skyLight.w))
        color += frame.sunTint.rgb * frame.sun.w;
    return color * skyData.tint.rgb;
}

float3 skyRadiance(float3 ray) {
    return sky(ray, false);
}

float3 haze(float3 color, float3 direction, float distance) {
    return color;
}
