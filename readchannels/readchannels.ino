#include <Arduino.h>
#include <IBusBM.h>

IBusBM ibus;
const uint8_t NUM_CH = 10;
uint16_t ch[NUM_CH], prev[NUM_CH];
unsigned long lastPrint = 0;

void setup()
{
  Serial.begin(115200);
  while (!Serial)
  {
    ;
  }

  Serial1.begin(115200);
  ibus.begin(Serial1);
  for (uint8_t i = 0; i < NUM_CH; i++)
    ch[i] = prev[i] = 1500;
  Serial.println(F("IBusBM monitor (Leonardo, RX1=D0)"));
}

void loop()
{
  bool updated = false;
  for (uint8_t i = 0; i < NUM_CH; i++)
  {
    int v = ibus.readChannel(i);
    if (v >= 900 && v <= 2100)
    {
      ch[i] = (uint16_t)v;
      if (abs((int)ch[i] - (int)prev[i]) > 2)
        updated = true;
    }
  }

  if (updated || (millis() - lastPrint > 500))
  {
    lastPrint = millis();
    for (uint8_t i = 0; i < NUM_CH; i++)
      prev[i] = ch[i];

    Serial.print(F("CH1(Roll):"));
    Serial.print(ch[0]);
    Serial.print(F("  CH2(Pitch):"));
    Serial.print(ch[1]);
    Serial.print(F("  CH3(Thr):"));
    Serial.print(ch[2]);
    Serial.print(F("  CH4(Yaw):"));
    Serial.println(ch[3]);
  }
  delay(100);
}
