int analogInput[2] = {A0,A1};
int value[2] = {0,0};  
 
void setup()
{
  for(int i=0; i<2; i++)
  {
    pinMode(analogInput[i], INPUT);  
  }
  Serial.begin(9600);
}

void loop()
{
  for(int i=0; i<2; i++)
  {
    value[i] = analogRead(analogInput[i]);
  }

  Serial.print(value[0]);
  Serial.print(",");
  Serial.println(value[1]);
  
  
  delay(2);
}