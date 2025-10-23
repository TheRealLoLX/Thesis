#include <Arduino.h>

#define PPM_PIN       10
#define CHANNELS      8
#define PULSE_US      400
#define FRAME_US      20000
#define NEGATIVE_PPM  1   // idle HIGH, lehúzott pulzusok

#define RC_MIN 1000
#define RC_MID 1500
#define RC_MAX 2000

uint16_t ch[CHANNELS] = {RC_MID,RC_MID,1000,RC_MID, RC_MID,RC_MID,RC_MID,RC_MID};

void sendFrame() {
  if (NEGATIVE_PPM) digitalWrite(PPM_PIN, HIGH); else digitalWrite(PPM_PIN, LOW);
  uint32_t sum = 0;
  for (uint8_t i=0;i<CHANNELS;i++) {
    if (NEGATIVE_PPM) { digitalWrite(PPM_PIN, LOW); delayMicroseconds(PULSE_US); digitalWrite(PPM_PIN, HIGH); }
    else              { digitalWrite(PPM_PIN, HIGH); delayMicroseconds(PULSE_US); digitalWrite(PPM_PIN, LOW); }
    uint16_t v = ch[i]; if (v<RC_MIN) v=RC_MIN; if (v>RC_MAX) v=RC_MAX;
    delayMicroseconds(v - PULSE_US);
    sum += v;                       // ← csak a csatorna-időket összegezzük
  }
  int32_t syncGap = (int32_t)FRAME_US - (int32_t)sum;  // ← NINCS újabb -CHANNELS*PULSE_US
  if (syncGap < 0) syncGap = 0;
  delayMicroseconds((uint32_t)syncGap);
}

void setup(){ pinMode(PPM_PIN,OUTPUT); digitalWrite(PPM_PIN, HIGH); }
void loop(){ sendFrame(); }
