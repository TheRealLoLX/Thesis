#include <Arduino.h>

#define PPM_PIN 10
#define CHANNELS 6
#define PULSE_US 400
#define FRAME_US 20000
#define NEGATIVE_PPM 0

#define RC_MIN 1000
#define RC_MID 1500
#define RC_MAX 2000

#define LINK_BAUD 115200
#define LINK_TIMEOUT 100

volatile uint16_t ch[CHANNELS] = {
    RC_MID, RC_MID, 1000, RC_MID, RC_MID, RC_MID};

unsigned long lastUpdateMs = 0;
static char lineBuf[64];
static uint8_t lineLen = 0;

void applyFailsafe()
{
  noInterrupts();
  ch[0] = RC_MID;
  ch[1] = RC_MID;
  ch[2] = RC_MIN;
  ch[3] = RC_MID;
  ch[4] = ch[5] = ch[6] = ch[7] = RC_MID;
  interrupts();
}

inline uint16_t clampRC(int v)
{
  if (v < RC_MIN)
    return RC_MIN;
  if (v > RC_MAX)
    return RC_MAX;
  return (uint16_t)v;
}

void pollSerial()
{
  while (Serial.available())
  {
    char c = (char)Serial.read();
    if (c == '\r')
      continue;
    if (c != '\n' && lineLen < sizeof(lineBuf) - 1)
    {
      lineBuf[lineLen++] = c;
      continue;
    }
    lineBuf[lineLen] = '\0';
    int vals[8];
    uint8_t got = 0;
    char *p = lineBuf;
    while (*p && got < 8)
    {
      while (*p == ' ')
        p++;
      if (!*p)
        break;
      char *endp = nullptr;
      long v = strtol(p, &endp, 10);
      if (endp == p)
        break;
      vals[got++] = (int)v;
      p = endp;
    }
    if (got >= 4)
    {
      noInterrupts();
      ch[0] = clampRC(vals[0]);
      ch[1] = clampRC(vals[1]);
      ch[2] = clampRC(vals[2]);
      ch[3] = clampRC(vals[3]);

      ch[4] = (got > 4) ? clampRC(vals[4]) : RC_MID;
      ch[5] = (got > 5) ? clampRC(vals[5]) : RC_MID;
      ch[6] = (got > 6) ? clampRC(vals[6]) : RC_MID;
      ch[7] = (got > 7) ? clampRC(vals[7]) : RC_MID;
      interrupts();
      lastUpdateMs = millis();
    }
    lineLen = 0;
  }
}

void sendPPMFrameBlocking()
{
  if (NEGATIVE_PPM)
    digitalWrite(PPM_PIN, HIGH);
  else
    digitalWrite(PPM_PIN, LOW);
  uint32_t sum = 0;
  uint16_t loc[CHANNELS];
  noInterrupts();
  for (uint8_t i = 0; i < CHANNELS; i++)
    loc[i] = ch[i];
  interrupts();
  for (uint8_t i = 0; i < CHANNELS; i++)
  {
    if (NEGATIVE_PPM)
    {
      digitalWrite(PPM_PIN, LOW);
      delayMicroseconds(PULSE_US);
      digitalWrite(PPM_PIN, HIGH);
    }
    else
    {
      digitalWrite(PPM_PIN, HIGH);
      delayMicroseconds(PULSE_US);
      digitalWrite(PPM_PIN, LOW);
    }
    uint16_t v = loc[i];
    if (v < RC_MIN)
      v = RC_MIN;
    if (v > RC_MAX)
      v = RC_MAX;
    delayMicroseconds(v - PULSE_US);
    sum += v;
  }
  int32_t syncGap = (int32_t)FRAME_US - (int32_t)sum;
  if (syncGap < 0)
    syncGap = 0;
  delayMicroseconds((uint32_t)syncGap);
}

void setup()
{
  pinMode(PPM_PIN, OUTPUT);
  if (NEGATIVE_PPM)
    digitalWrite(PPM_PIN, HIGH);
  else
    digitalWrite(PPM_PIN, LOW);
  Serial.begin(LINK_BAUD);
  lastUpdateMs = millis();
}

void loop()
{
  pollSerial();
  if (millis() - lastUpdateMs > LINK_TIMEOUT)
  {
    applyFailsafe();
    lastUpdateMs = millis();
  }
  sendPPMFrameBlocking();
}
