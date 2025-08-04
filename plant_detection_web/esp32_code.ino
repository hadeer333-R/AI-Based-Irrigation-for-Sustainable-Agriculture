#include <WiFi.h>
#include <HTTPClient.h>

const char* ssid = "";
const char* password = "";
const int waterSensorPin = A2;
const int relayPin = A3;
const int lowThreshold = 250;
const int middleThreshold = 500;
const int highThreshold = 1000;

#define SENSOR_PIN A0
#define RELAY_PIN A5
#define SENSOR_TWO_PIN A1
#define RELAY_TWO_PIN A4

#define LED_RED 2
#define LED_ORANGE 3
#define LED_YELLOW 4

void setup() {
  Serial.begin(115200);
  
  pinMode(waterSensorPin, INPUT);
  pinMode(relayPin, OUTPUT);
  pinMode(RELAY_PIN, OUTPUT);
  pinMode(SENSOR_PIN, INPUT);
  pinMode(RELAY_TWO_PIN, OUTPUT);
  pinMode(SENSOR_TWO_PIN, INPUT);
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_ORANGE, OUTPUT);
  pinMode(LED_YELLOW, OUTPUT);

  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(1000);
    Serial.println("📶 Connecting to WiFi...");
  }
  Serial.println("✅ WiFi Connected!");
}

void sendToServer(int moisture1, int moisture2, int waterLevel) {
  float temperature = 0; 

  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin("http://192.168.1.10:8000/update_data");
    http.addHeader("Content-Type", "application/json");

    String json = "{\"soilMoisture\": " + String(moisture1) +
                  ", \"waterLevel\": " + String(waterLevel) +
                  ", \"temperature\": " + String(temperature) + "}";

    int responseCode = http.POST(json);
    Serial.println("📡 Data sent, code: " + String(responseCode));
    http.end();
  }
}

void loop() {
  digitalWrite(LED_RED, LOW);
  digitalWrite(LED_ORANGE, LOW);
  digitalWrite(LED_YELLOW, LOW);

  int waterLevel = analogRead(waterSensorPin);
  Serial.print("Water Sensor: ");
  Serial.println(waterLevel);

  if (waterLevel <= lowThreshold) {
    digitalWrite(relayPin, HIGH);
    digitalWrite(LED_RED, HIGH);
  } else if (waterLevel <= middleThreshold) {
    digitalWrite(relayPin, LOW);
    digitalWrite(LED_ORANGE, HIGH);
  } else {
    digitalWrite(relayPin, LOW);
    digitalWrite(LED_YELLOW, HIGH);
  }

  int sensor1Raw = analogRead(SENSOR_PIN);
  int moisture1 = 0;
  bool sensor1Connected = true;

  if (sensor1Raw < 50 || sensor1Raw > 1020) {
    sensor1Connected = false;
    moisture1 = -1;
    Serial.println("❌ Soil Sensor 1 Not Connected");
    digitalWrite(RELAY_PIN, LOW);
  } else {
    moisture1 = map(sensor1Raw, 1023, 300, 0, 100);
    moisture1 = constrain(moisture1, 0, 100);
    Serial.print("✅ Soil Moisture 1 (%): ");
    Serial.println(moisture1);
    digitalWrite(RELAY_PIN, moisture1 >= 60 ? HIGH : LOW);
  }

  int sensor2Raw = analogRead(SENSOR_TWO_PIN);
  int moisture2 = 0;
  bool sensor2Connected = true;

  if (sensor2Raw < 50 || sensor2Raw > 1020) {
    sensor2Connected = false;
    moisture2 = -1;
    Serial.println("❌ Soil Sensor 2 Not Connected");
    digitalWrite(RELAY_TWO_PIN, LOW);
  } else {
    moisture2 = map(sensor2Raw, 1023, 300, 0, 100);
    moisture2 = constrain(moisture2, 0, 100);
    Serial.print("✅ Soil Moisture 2 (%): ");
    Serial.println(moisture2);
    digitalWrite(RELAY_TWO_PIN, moisture2 >= 60 ? HIGH : LOW);
  }

  sendToServer(moisture1, moisture2, waterLevel);

  delay(5000);
}
