pie = 3.14
a_radius = 8.4
an_area = pie*a_radius*a_radius
print(an_area)

circle_area = lambda r: pie*r*r
print (circle_area(3))

def make_rectangle_area(width):   #takes width and returns a function
    def area_for_height(height): #The function that returns an area of rectangle with variable height(parameter) and fixed width
        area = width * height
        return area
    return area_for_height

width_three = make_rectangle_area(3)
print (width_three(2))

def double_result_of_f(f):
    return lambda z: 2*f(z)

def add3(x): return x+3

print(double_result_of_f(add3)(4))

def abs(x):
    return -x if x < 0 else x

def silly_abs(x):
    x_is_negative = (x < 0)
    return -x if x_is_negative else x

def recursive_remainder(x,y):
    return x if x < y else recursive_remainder(x-y,y)

def remainder(x,y):
    r = x
    while (r >= y):
        r = r - y
    return r

print(recursive_remainder(10,3))
print(remainder(10,3))