// Optional hardware link: python sofa/live_server.py --mesh h2 --serial COM3   (or /dev/ttyACM0)
// The bridge sends one line per new target pressure:  "P,<kPa>\n"
// This sketch converts it to a 0-5 V analogue set-point for a proportional pressure regulator
// (e.g. 0-10 V / 0-6 bar types need an op-amp gain of 2) through PWM + RC filter on pin 9.
// CHECK the regulator's input range and pressure limits before connecting; keep a relief valve on the line.
const float P_MAX_KPA = 600.0;     // pressure at full-scale set-point
const int PWM_PIN = 9;
String line;
void setup() { Serial.begin(115200); pinMode(PWM_PIN, OUTPUT); analogWrite(PWM_PIN, 0); }
void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      if (line.startsWith("P,")) {
        float p = line.substring(2).toFloat();
        p = constrain(p, 0, P_MAX_KPA);
        analogWrite(PWM_PIN, (int)(255.0 * p / P_MAX_KPA));
      }
      line = "";
    } else if (line.length() < 32) line += c;
  }
}
