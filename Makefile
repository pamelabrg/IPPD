CC      = mpicc
CFLAGS  = -O2 -Wall -fopenmp
TARGET  = heat2d
SRC     = src/heat2d.c

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) -lm

clean:
	rm -f $(TARGET)
