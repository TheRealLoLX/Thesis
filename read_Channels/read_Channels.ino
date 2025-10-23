#include <Arduino.h>
#include <IBusBM.h>

IBusBM ibus;                   // iBUS olvasó
const uint8_t NUM_CH = 10;     // iA10B = 10 csatorna

uint16_t ch[NUM_CH], prev[NUM_CH];
unsigned long lastPrint = 0;

void setup() {
  Serial.begin(115200);        // USB soros
  while (!Serial) { ; }        // Leonardo: várunk, míg a PC megnyitja

  Serial1.begin(115200);       // iBUS a Serial1-en (Leonardo: RX1 = D0)
  ibus.begin(Serial1);         // átadjuk a streamet a könyvtárnak

  for (uint8_t i=0;i<NUM_CH;i++) ch[i] = prev[i] = 1500;

  Serial.println(F("IBusBM monitor (Leonardo, RX1=D0)"));
}

void loop() {
  bool updated = false;

  // IBusBM-ben a readChannel(0..N-1) elérhető; ha nincs új adat, az előzőt adja vissza
  for (uint8_t i = 0; i < NUM_CH; i++) {
    int v = ibus.readChannel(i);     // 1000..2000 (0, ha még semmi)
    if (v >= 900 && v <= 2100) {
      ch[i] = (uint16_t)v;
      if (abs((int)ch[i] - (int)prev[i]) > 2) updated = true;
    }
  }

  // csak változásra vagy 500 ms-onta írjunk
  if (updated || (millis() - lastPrint > 500)) {
    lastPrint = millis();
    for (uint8_t i=0;i<NUM_CH;i++) prev[i] = ch[i];

    Serial.print(F("CH1(Roll):"));   Serial.print(ch[0]);
    Serial.print(F("  CH2(Pitch):"));Serial.print(ch[1]);
    Serial.print(F("  CH3(Thr):"));  Serial.print(ch[2]);
    Serial.print(F("  CH4(Yaw):"));  Serial.println(ch[3]);
  }

  delay(100);
}
