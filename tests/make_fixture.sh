#!/usr/bin/env bash
# Builds tests/fixture.wav: 10 min of room noise with Hebrew TTS speech, an
# impact sound and a long quiet stretch, at known times.
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d)
say -v Carmit -o "$T/calm.aiff"  "בוקר טוב ילדים. עכשיו נאכל ארוחת בוקר ואחר כך נצא לחצר."
say -v Carmit -o "$T/harsh.aiff" "תשתוק כבר! סתום את הפה!"
say -v Carmit -o "$T/threat.aiff" "אם לא תפסיק לבכות אני ארביץ לך."
ffmpeg -v error -y \
  -f lavfi -i "anoisesrc=color=pink:amplitude=0.03:duration=600:sample_rate=16000" \
  -i "$T/calm.aiff" -i "$T/harsh.aiff" -i "$T/threat.aiff" \
  -f lavfi -i "aevalsrc='0.9*sin(2*PI*180*t)*exp(-40*t)+0.6*(random(0)-0.5)*exp(-60*t)':d=0.4:s=16000" \
  -filter_complex "\
[0]volume=enable='between(t,360,510)':volume=0.02[bg];\
[1]aresample=16000,volume=1.0,adelay=60000|60000[a];\
[2]aresample=16000,volume=6.0,adelay=120000|120000[b];\
[3]aresample=16000,volume=6.0,adelay=540000|540000[c];\
[4]volume=1.0,adelay=240000|240000[d];\
[bg][a][b][c][d]amix=inputs=5:duration=first:normalize=0,alimiter=limit=0.95[out]" \
  -map "[out]" -ac 1 -ar 16000 fixture.wav
rm -rf "$T"
echo "wrote tests/fixture.wav"
