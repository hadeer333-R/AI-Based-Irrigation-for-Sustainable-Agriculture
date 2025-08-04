#define trigPin   10
#define echoPin  11
#define tankRelayPin 12  

#define ledRed     5
#define ledYellow  4
#define ledGreen   3

bool pumpOn = false;

int getFilteredDistance() {
  long sum = 0;
  int valid = 0;

  for (int i = 0; i < 5; i++) {
    digitalWrite(trigPin, LOW);
    delayMicroseconds(2);
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);

    long duration = pulseIn(echoPin, HIGH, 30000);
    int dist = duration * 0.034 / 2;

    if (dist >= 2 && dist <= 400) {
      sum += dist;
      valid++;
    }

    delay(50);
  }

  if (valid == 0) return -1;
  return sum / valid;
}

#define SENSOR_1 A0
#define SENSOR_2 A1
#define SENSOR_3 A2

#define relay1  7  
#define relay2  8  
#define relay3  9 
#define relay4 6  

bool flag1 = false;
bool flag2 = false;
bool flag3 = false;

void setup() {
  Serial.begin(9600);

  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);
  pinMode(tankRelayPin, OUTPUT);
  pinMode(ledRed, OUTPUT);
  pinMode(ledYellow, OUTPUT);
  pinMode(ledGreen, OUTPUT);
  pinMode(relay1, OUTPUT);
  pinMode(relay2, OUTPUT);
  pinMode(relay3, OUTPUT);
  pinMode(relay4, OUTPUT);
  pinMode(SENSOR_1, INPUT);
  pinMode(SENSOR_2, INPUT);
  pinMode(SENSOR_3, INPUT);
  digitalWrite(tankRelayPin, HIGH);
  digitalWrite(relay1, HIGH);
  digitalWrite(relay2, HIGH);
  digitalWrite(relay3, HIGH);
  digitalWrite(relay4, HIGH);
}

void loop() {
  int distance = getFilteredDistance();

  if (distance == -1 || distance > 80) {
    Serial.println("Reading error: invalid distance");
  } else {
    const int max_distance = 60;
    const int min_distance = 5;
    int level_percent = constrain((max_distance - distance) * 100 / (max_distance - min_distance), 0, 100);

    Serial.print("Distance: ");
    Serial.print(distance);
    Serial.print(" cm  |  Level: ");
    Serial.print(level_percent);
    Serial.println(" %");

    if (level_percent < 20) pumpOn = true;
    if (level_percent >= 80) pumpOn = false;

    if (pumpOn) {
      digitalWrite(tankRelayPin, LOW);
      Serial.println("Tank Pump: ON");
    } else {
      digitalWrite(tankRelayPin, HIGH);
      Serial.println("Tank Pump: OFF");
    }

    if (level_percent < 20) {
      digitalWrite(ledRed, HIGH);
      digitalWrite(ledYellow, LOW);
      digitalWrite(ledGreen, LOW);
    } else if (level_percent >= 40 && level_percent <= 70) {
      digitalWrite(ledRed, LOW);
      digitalWrite(ledYellow, HIGH);
      digitalWrite(ledGreen, LOW);
    } else if (level_percent >= 80) {
      digitalWrite(ledRed, LOW);
      digitalWrite(ledYellow, LOW);
      digitalWrite(ledGreen, HIGH);
    } else {
      digitalWrite(ledRed, LOW);
      digitalWrite(ledYellow, LOW);
      digitalWrite(ledGreen, LOW);
    }
  }

  int moisture1 = analogRead(SENSOR_1);
  int percent1 = map(moisture1, 0, 1023, 100, 0);

  int moisture2 = analogRead(SENSOR_2);
  int percent2 = map(moisture2, 0, 1023, 100, 0);

  int moisture3 = analogRead(SENSOR_3);
  int percent3 = map(moisture3, 0, 1023, 100, 0);

  flag1 = (percent1 > 0 && percent1 < 60);
  flag2 = (percent2 > 0 && percent2 < 60);
  flag3 = (percent3 > 0 && percent3 < 60);

  digitalWrite(relay1, flag1 ? LOW : HIGH);
  digitalWrite(relay2, flag2 ? LOW : HIGH);
  digitalWrite(relay3, flag3 ? LOW : HIGH);

  Serial.print("Moisture 1: "); Serial.print(percent1); Serial.println(" %");
  Serial.print("Moisture 2: "); Serial.print(percent2); Serial.println(" %");
  Serial.print("Moisture 3: "); Serial.print(percent3); Serial.println(" %");

  if (flag1 || flag2 || flag3) {
    digitalWrite(relay4, LOW);  
    Serial.println("Irrigation Pump: ON");
  } else {
    digitalWrite(relay4, HIGH);
    Serial.println("Irrigation Pump: OFF");
  }

  Serial.println("-----------------------------");
  delay(1000);
}
