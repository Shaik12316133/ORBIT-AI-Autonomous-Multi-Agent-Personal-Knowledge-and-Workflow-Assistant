from pydantic import BaseModel, Field


class User(BaseModel):
    id: int
    name: str = Field(min_length=2, max_length=20,
                      description='users full name', examples=['Alice', 'Chow'])
    age: int = Field(ge=15, le=20)


user = User(
    id='01',
    name='Chowtie',
    age='20'
)

print(user)
