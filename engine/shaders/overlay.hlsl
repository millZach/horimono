#include "scene.hlsli"

[[vk::binding(23)]] Texture2D<float4> font;

struct GuiVertex {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

GuiVertex overlayVS([[vk::location(0)]] float2 pos : POSITION,
                    [[vk::location(1)]] float2 uv : TEXCOORD0,
                    [[vk::location(2)]] float4 color : COLOR0) {
    GuiVertex v;
    v.position = float4(pos * frame.outputSize.zw * 2 - 1, 0, 1);
    v.uv = uv;
    v.color = color;
    return v;
}

float4 overlayPS(GuiVertex v) : SV_Target {
    return v.color * font.SampleLevel(repeatSampler, v.uv, 0);
}
