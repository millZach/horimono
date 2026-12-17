// Sky for camera rays, reflections, diffuse light and distant haze.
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
    float3 zenith = lerp(skyData.zenithNight, skyData.zenithDay, day);
    float3 horizon = lerp(skyData.horizonNight, skyData.horizonDay, day);
    float fade = exp(-skyData.fade * height);
    float3 daylight = lerp(zenith, horizon, fade);
    float3 dusk = lerp(skyData.zenithDusk, skyData.horizonDusk + skyData.duskGlow*alignment,
                       exp(-skyData.duskFade * height));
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
    if (skyData.orbitalBand.w <= 0) return skyColor;
    // Intersect a shell of radius 1.4 from a point on a unit sphere.
    float3 onShell = float3(0,1,0) + (sqrt(ray.y*ray.y + .96) - ray.y)*ray;
    float s = dot(skyData.orbitalBand.xyz, onShell) / skyData.orbitalBand.w;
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

// Fit to hemispherical radiance samples of the reference world with its
// solar disc disabled. The sky node measures azimuth clockwise from north.
// Its forward scatter is on the opposite X bearing from the direct source.
float3 referenceLight(float3 ray) {
    float h = max(0, ray.y);
    float mu = min(1, dot(ray, float3(-frame.sun.x, frame.sun.yz)));
    float3 base = (float3(.004314,.009595,.029047) + h * float3(.144989,.297436,.593073))
                / (float3(.002046,.005098,.019621) + h * (float3(.04152,.08201,.16185) + h));
    float3 rayleigh = base * (1 + float3(.7867,.7302,.5950) * mu * mu);
    float3 aerosol = float3(-.001634,-.000537,.001873) + float3(.004488,.003497,.001699) / (h + .015561);
    float3 radiance = rayleigh + aerosol * pow(1.02271 - mu, -1.36887);
    if (ray.y >= 0) return radiance;
    // Scattering below the geometric horizon drops away much faster.
    float down = max(.004, -ray.y);
    float3 below = float3(.009604,.016086,.027674) / (down + float3(0,.003168,.010899));
    below *= 1 + float3(.5465,.5421,.4229) * mu * mu;
    float3 dust = float3(0,0,.000256) + float3(.002058,.001682,.000986) / (down + .005397);
    below += dust * pow(1.03488 - mu, -1.616);
    return lerp(radiance, below, smoothstep(0,.016,-ray.y));
}

float3 daylightSky(float3 ray, bool includeSun) {
    float day = frame.sunTint.w;
    float align = saturate(dot(ray,frame.sun.xyz));
    float3 color = atmosphere(ray);
    if (ray.y <= 0) return color;
    float3 stars = ray*skyData.starScale;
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
    float2 p = ray.xz / (ray.y + skyData.cloudHeight) * skyData.cloudScaleOffset.xy + skyData.cloudScaleOffset.zw;
    p += skyData.distortion * (float2(noise(p*2.1), noise(p*2.1+5.2)) - .5);
    float cover = cloudField(p);
    float side = cloudField(p + solarDirection().xz*.13);
    float thickness = smoothstep(skyData.coverLow,skyData.coverHigh,cover) * smoothstep(.01,.145,ray.y);
    float light = saturate(.52 + (cover - side)*4);
    float3 cloud = lerp(skyData.cloudShade, skyData.cloudLight, light);
    cloud = lerp(skyData.cloudNight * (.5 + light), cloud, day);
    cloud = lerp(cloud, lerp(skyData.duskShade,skyData.duskLight,light),twilight());
    return lerp(color, cloud, thickness*skyData.opacity);
}

// Groups of cumulus share a low, fairly level base. Wrap the billow seeds
// round the compass and distort the outlines at a finer angular scale.
float3 morningCloud(float3 ray, float3 clear) {
    if (ray.y < .125 || ray.y > .218) return clear;
    float2 ring = normalize(ray.xz);
    float bank = noise(ring * 9 + float2(2.3,5.7));
    float u = atan2(ring.x,-ring.y) * (288 / (2*PI));
    float v = (ray.y - .161 + .009 * (.5 - bank)) * (288 / (2*PI));
    float2 p = ring * (90 - v*3.4);
    float grain = cloudField(p * 2.7) - .5;
    float rough = noise(p * 1.2) - .5;
    float bulb = -10;
    float light = 0;
    [unroll] for (int i = -1; i <= 1; ++i) {
        float cell = floor(u) + i;
        float seed = cell - floor(cell / 288) * 288;
        float radius = .055 + .74*hash21(float2(seed,2)) + .95*(bank - .5);
        float x = u - cell - .5 + .48*(hash21(float2(seed,4)) - .5);
        float y = v - .28*radius + .15*(hash21(float2(seed,8)) - .5);
        float2 q = float2(x * .62,y*1.24);
        float edge = radius - length(q);
        float face = saturate(.42 + .65*(q.y - .46*q.x) / max(.18,radius));
        light = lerp(light,face,smoothstep(-.12,.12,edge-bulb));
        bulb = max(bulb,edge);
    }
    float density = min(bulb, v + .25) + .48*grain + .30*rough;
    float alpha = smoothstep(-.08,.14,density);
    float sun = saturate(.84*light + .14*v - .94*grain - .41*rough);
    float3 cloud = lerp(float3(.115,.132,.245),float3(.58,.303,.278),sun);
    cloud += float3(.88,.64,.41) * smoothstep(.66,1,sun);
    return lerp(clear,cloud,.83*alpha);
}

float3 sky(float3 ray, bool includeSun = true) {
    float weight = frame.groundLight.w;
    if (weight <= 0) return daylightSky(ray, includeSun);
    // As in the reference setup, the camera has a different sky balance
    // from a diffuse ray. Undo the secondary-ray balance before grading.
    float3 grade = lerp(float3(.2762,.2631,.2492), float3(.0334,.0711,.1213),
                        saturate((ray.y - .10) / .18));
    float3 color = referenceLight(ray) * grade / float3(1, .9, .76);
    color = morningCloud(ray, color);
    if (weight >= 1) return color;
    return lerp(daylightSky(ray, includeSun), color, weight);
}

// A diffuse miss sees the world before the camera-only colour adjustment.
// The direct source is sampled separately by the shadow pass.
float3 skyRadiance(float3 ray) {
    float weight = frame.groundLight.w;
    if (weight >= 1) return referenceLight(ray);
    float3 color = daylightSky(ray, false);
    if (weight <= 0) return color;
    return lerp(color, referenceLight(ray), weight);
}

float3 haze(float3 color, float3 d, float distance) {
    float density = lerp(skyData.nightDensity, skyData.dayDensity, frame.sunTint.w);
    float amount = 1 - exp(-density * max(0, distance - skyData.hazeStart));
    return lerp(color, atmosphere(normalize(float3(d.x, .16, d.z))) * skyData.hazeStrength, amount);
}
