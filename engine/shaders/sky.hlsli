// Single sky model for visible rays, reflections and the fog colour.
float twilight() {
    return 1 - smoothstep(.08, 1.22, abs(abs(frame.eyeHours.w - 12) - 6));
}

float3 solarDirection() {
    return frame.sun.xyz * (abs(frame.eyeHours.w - 12) > 6 ? -1 : 1);
}

float3 atmosphere(float3 ray) {
    float day = frame.sunTint.w;
    float alignment = saturate(dot(ray, solarDirection()));
    float height = saturate(ray.y);
    float3 zenith = lerp(float3(.004, .012, .054), float3(.028, .175, .57), day);
    float3 horizon = lerp(float3(.105, .193, .345), float3(1.02, 1.38, 1.85), day);
    float fade = exp(-4.55 * height);
    float3 daylight = lerp(zenith, horizon, fade);
    float3 dusk = lerp(float3(.053,.039,.148), float3(.81,.193,.10) + float3(2,.69,.146)*alignment,
                       exp(-4.3 * height));
    return lerp(daylight, dusk, twilight());
}

float hash21(float2 p) {
    uint h = asuint(int(p.x))*0xb5297a4d + asuint(int(p.y))*0x68e31da4;
    h = (h ^ (h >> 16)) * 0x1b56c4e9;
    h = (h ^ (h >> 13)) * 0x85ebca6b;
    return ((h ^ (h >> 16)) >> 8) / 16777216.;
}

float noise(float2 p) {
    float2 i = floor(p), f = frac(p);
    f *= f * (3 - 2*f);
    return lerp(lerp(hash21(i),hash21(i+float2(1,0)),f.x),
                lerp(hash21(i+float2(0,1)),hash21(i+1),f.x),f.y);
}

float cloudField(float2 p) {
    float value = 0, weight = .435;
    [unroll] for (int i = 0; i < 7; ++i) {
        value += weight * noise(p);
        p = float2(1.7*p.x + 1.24*p.y, -1.24*p.x + 1.7*p.y) + 3.76;
        weight *= .574;
    }
    return value;
}

float3 band(float3 ray, float3 skyColor) {
    if (frame.orbitalBand.w <= 0) return skyColor;
    // Intersect a shell of radius 1.4 from a point on a unit sphere.
    float3 onShell = float3(0,1,0) + (sqrt(ray.y*ray.y + .96) - ray.y)*ray;
    float s = dot(frame.orbitalBand.xyz, onShell) / frame.orbitalBand.w;
    float u = abs(s);
    float day = frame.sunTint.w;
    float rim = exp(-32*abs(u-.87));
    float gap = smoothstep(.005,.16,u);
    float angle = atan2(onShell.z, onShell.x);
    float bays = .5 + .5 * cos(424*angle);
    float port = smoothstep(.948,.999,cos(93*angle)) * (1-smoothstep(.31,.6,u));
    float lit = (.54 + .15*bays) * gap + .71*rim + port;
    float veil = smoothstep(.02,.39,ray.y) * (1 - smoothstep(.9,1.08,u));
    float3 metal = lerp(float3(.29,.53,.87),float3(.97,1.27,1.48),day);
    float3 reflection = metal * lit + twilight()*float3(.59,.22,.1);
    return lerp(skyColor, reflection, veil*lerp(.83,.43,day))
         + exp(-u*.7) * float3(.037,.08,.14)*(1-day);
}

float3 sky(float3 ray, bool includeSun = true) {
    float day = frame.sunTint.w;
    float align = saturate(dot(ray,frame.sun.xyz));
    float3 color = atmosphere(ray);
    if (ray.y <= 0) return color;
    float3 stars = ray*116;
    float seed = hash21(floor(stars.xy) + floor(stars.z)*54);
    float glint = 1-smoothstep(.015,.165,length(frac(stars)-.5));
    color += smoothstep(.72,1,seed) * glint * (1-day) * (1-twilight());
    color = band(ray,color);

    if (includeSun) {
        float disc = smoothstep(.999962,.999994,align);
        color += frame.sunTint.rgb * frame.sun.w *
                 (.14 * pow(align,16) + .71*pow(align,640) + 17*disc);
    }

    // Project onto a cloud layer. The density slope along the light gives
    // each bank a bright edge and a shaded underside.
    float2 p = ray.xz / (ray.y + .09) * float2(1.14,1.65) + float2(7.72,2.43);
    p += .28 * (float2(noise(p*2.1), noise(p*2.1+5.2)) - .5);
    float cover = cloudField(p);
    float side = cloudField(p + solarDirection().xz*.13);
    float thickness = smoothstep(.471,.657,cover) * smoothstep(.01,.145,ray.y);
    float light = saturate(.52 + (cover - side)*4);
    float3 cloud = lerp(float3(.49,.67,.91), float3(2.25,2.28,2.33), light);
    cloud = lerp(float3(.045,.087,.16) * (.5 + light), cloud, day);
    cloud = lerp(cloud, lerp(float3(.21,.074,.143),float3(2.34,.63,.19),light),twilight());
    return lerp(color, cloud, thickness*.87);
}
