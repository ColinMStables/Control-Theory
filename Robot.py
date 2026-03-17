import numpy as np
import matplotlib.pyplot as plt

class Point():
    def __init__(self, x=0.0, y=0.0):
        self.x = x
        self.y = y

    def get_distance(self, point):
        if not isinstance(point, Point):
            raise ValueError("Can only calculate distance to another Point")
        return np.sqrt((self.x - point.x) ** 2 + (self.y - point.y) ** 2)

    def __add__(self, value):
        if not isinstance(value, Point):
            raise ValueError("Can only add Point to Point")
        return Point(self.x + value.x, self.y + value.y)

    def __eq__(self, value):
        if not isinstance(value, Point):
            return False
        return self.x == value.x and self.y == value.y
    
class Path():
    def __init__(self):
        self.points = []

    def add_point(self, point):
        if not isinstance(point, Point):
            raise ValueError("Can only add Point to Path")
        self.points.append(point)

    def get_length(self):
        length = 0.0
        for i in range(1, len(self.points)):
            length += self.points[i-1].get_distance(self.points[i])
        return length
    
    def plot_path(self):
        x = [point.x for point in self.points]
        y = [point.y for point in self.points]

        plt.plot(x, y, 'yx')
        plt.xlabel('X position')
        plt.ylabel('Y position')
        plt.title('Path')
        plt.grid()

class Robot_Theta:
    def __init__(self):
        self.position = Point(0.0, 0.0)
        self.total_v = 0.0
        self.angular_v = 0.0
        self.theta = 0.0
        self.path = []

    @property
    def positon(self):
        return self.position
    
    @positon.setter
    def positon(self, value):
        if isinstance(value, Point):
            self.position = value
        elif isinstance(value, tuple) and len(value) == 2:
            self.position = Point(value[0], value[1])
        else:
            raise ValueError("Position must be a Point or a tuple of (x, y)")
    
    def add_velocity(self, v, w):
        self.total_v += v
        self.angular_v += w

    def update_time(self, dt):
        self.position.x += dt * self.total_v * np.cos(self.theta)
        self.position.y += dt * self.total_v * np.sin(self.theta)  
        self.theta += dt * self.angular_v

        self.path.append((self.position.x, self.position.y))

    def plot_position(self, plot_type = 'bo'):
        for x,y in self.path:
            plt.plot(x, y, plot_type)

        plt.plot(self.position.x, self.position.y, 'ro')

        plt.xlabel('X position')
        plt.ylabel('Y position')
        plt.title('Robot Position')
        plt.grid()

class Robot_XY:
    def __init__(self):
        self.position = Point(0.0, 0.0)

        self.x_v = 0.0
        self.y_v = 0.0

        self.path = []

    @property
    def positon(self):
        return self.position
    
    @positon.setter
    def positon(self, value):
        if isinstance(value, Point):
            self.position = value
        elif isinstance(value, tuple) and len(value) == 2:
            self.position = Point(value[0], value[1])
        else:
            raise ValueError("Position must be a Point or a tuple of (x, y)")
    
    def add_velocity(self, v_x, v_y):
        self.x_v += v_x
        self.y_v += v_y

    def update_time(self, dt):
        self.position.x += dt  * self.x_v
        self.position.y += dt * self.y_v

        self.path.append((self.position.x, self.position.y))

    def plot_position(self):
        for x,y in self.path:
            plt.plot(x, y, 'bo')

        plt.plot(self.position.x, self.position.y, 'ro')

        plt.xlabel('X position')
        plt.ylabel('Y position')
        plt.title('Robot Position')
        plt.grid()


# Testing the robot class
if __name__ == "__main__":
    robot = Robot_XY()
    robot2 = Robot_Theta()
    robot.positon = (0,0)
    robot2.positon = (0,0)
    
    path = Path()

    # Creates a wiggly path
    for i in range(40):
        point = Point(i + 0.5, 2*np.cos(i/2) - 1)
        rotation_matrix = np.array([[np.cos(np.pi/4), np.sin(np.pi/4)],
                                     [-np.sin(np.pi/4),  np.cos(np.pi/4)]])
        rotated_point = np.dot(rotation_matrix, np.array([point.x, point.y]))
        point = Point(rotated_point[0], rotated_point[1])
        path.add_point(point)

    # Move the robot
    Kp = 8
    Kd = 1

    r2Kp = 5
    r2Kd = 3
    prev_error_x = 0.0
    prev_error_y = 0.0

    r2_prev_error_t = 0.0
    r2_prev_error_v = 0.0
    #PID controller
    for i in range(40):

        error_x = path.points[i].x - robot.positon.x
        error_y = path.points[i].y - robot.positon.y

        r2_error_v = path.points[i].get_distance(robot2.positon)
        r2_error_theta = np.arctan2(path.points[i].y - robot2.positon.y, path.points[i].x - robot2.positon.x) - robot2.theta

        # Position Correction using Kp
        correction_v = (r2_error_v) * r2Kp
        correction_t = (r2_error_theta) * r2Kp * 3

        correction_v += (r2_error_v- r2_prev_error_v) * r2Kd
        correction_t += (r2_error_theta - r2_prev_error_t) * r2Kd

        # Position Correction using Kd
        correction_x = (error_x) * Kp
        correction_y = (error_y) * Kp

        correction_x += (error_x - prev_error_x) * Kd
        correction_y += (error_y - prev_error_y) * Kd

        prev_error_x = error_x
        prev_error_y = error_y

        r2_prev_error_t = r2_error_theta
        r2_prev_error_v = r2_error_v

        robot.x_v = correction_x
        robot.y_v = correction_y

        robot2.total_v = correction_v
        robot2.angular_v = correction_t

        robot.update_time(0.1)
        robot2.update_time(0.1)
        

    robot2.plot_position('go')
    robot.plot_position()
    path.plot_path()

    print("Final Robot Position: ", robot.positon.x, robot.positon.y)
    print("Expected Position: ", path.points[-1].x, path.points[-1].y)
    print("Difference: ", robot.positon.get_distance(path.points[-1]))

    plt.show()
