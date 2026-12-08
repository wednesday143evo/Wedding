import json


class Patient:

    def __init__(self, patient_id, name, age):
        self.patient_id = patient_id
        self.name = name
        self.age = age

    def display(self):
        print("Patient ID:", self.patient_id)
        print("Patient Name:", self.name)
        print("Patient Age:", self.age)


patients = []
appointments = []


# Save Records
def save_records():

    data = {
        "patients": [p.__dict__ for p in patients],
        "appointments": appointments
    }

    with open("hospital_records.json", "w") as file:
        json.dump(data, file, indent=4)


# Load Records
def load_records():

    global patients, appointments

    try:
        with open("hospital_records.json", "r") as file:
            data = json.load(file)

        patients = [
            Patient(**p) for p in data["patients"]
        ]

        appointments = data["appointments"]

    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        patients = []
        appointments = []


# Patient Registration
def register_patient():

    try:
        n = int(input("How many patients? "))

        if n <= 0:
            print("Enter a valid number!")
            return

        for i in range(n):

            print("\nEnter Patient Details")

            pid = input("Enter Patient ID: ")

            exists = False

            for p in patients:
                if p.patient_id == pid:
                    exists = True
                    break

            if exists:
                print("Patient ID Already Exists!")
                continue

            name = input("Enter Patient Name: ")
            age = int(input("Enter Patient Age: "))

            if age <= 0 or age > 120:
                print("Invalid Age!")
                continue

            p = Patient(pid, name, age)
            patients.append(p)

            print("Patient Registered Successfully!")

        save_records()

    except ValueError:
        print("Please Enter Valid Number and Age!")


# Search Patient
def search_patient():

    pid = input("Enter Patient ID to Search: ")

    for p in patients:

        if p.patient_id == pid:

            print("\nPatient Found!")
            p.display()
            return True

    print("Patient Not Found!")
    return False


# Appointment Booking
def book_appointment():

    pid = input("Enter Patient ID: ")

    found = False

    for p in patients:
        if p.patient_id == pid:
            found = True
            break

    if not found:
        print("Patient Not Registered!")
        return

    doctor = input("Enter Doctor Name: ")
    date = input("Enter Appointment Date: ")
    time = input("Enter Appointment Time: ")

    for a in appointments:

        if (a["doctor"].lower() == doctor.lower()
                and a["date"] == date
                and a["time"] == time):

            print("Appointment Slot Already Booked!")
            return

    appointment = {
        "patient_id": pid,
        "doctor": doctor,
        "date": date,
        "time": time
    }

    appointments.append(appointment)

    save_records()

    print("Appointment Booked Successfully!")


# View Appointments
def view_appointments():

    if not appointments:
        print("No Appointments Found!")
        return

    print("\n===== ALL APPOINTMENTS =====")

    for a in appointments:

        print("\nPatient ID:", a["patient_id"])
        print("Doctor Name:", a["doctor"])
        print("Appointment Date:", a["date"])
        print("Appointment Time:", a["time"])


# Cancel Appointment
def cancel_appointment():

    pid = input("Enter Patient ID to Cancel: ")

    for a in appointments:

        if a["patient_id"] == pid:

            appointments.remove(a)

            save_records()

            print("Appointment Cancelled Successfully!")
            return

    print("Appointment Not Found!")


# Reschedule Appointment
def reschedule_appointment():

    pid = input("Enter Patient ID: ")

    for a in appointments:

        if a["patient_id"] == pid:

            print("Old Date:", a["date"])
            print("Old Time:", a["time"])

            new_date = input("Enter New Date: ")
            new_time = input("Enter New Time: ")

            for other in appointments:

                if (other is not a
                        and other["doctor"].lower() ==
                        a["doctor"].lower()
                        and other["date"] == new_date
                        and other["time"] == new_time):

                    print("New Slot Already Booked!")
                    return

            a["date"] = new_date
            a["time"] = new_time

            save_records()

            print("Appointment Rescheduled Successfully!")
            return

    print("Appointment Not Found!")


# Main Program
load_records()

while True:

    print("\n===== HOSPITAL APPOINTMENT SYSTEM =====")

    print("1. Patient Registration")
    print("2. Search Patient")
    print("3. Book Appointment")
    print("4. View Appointments")
    print("5. Cancel Appointment")
    print("6. Reschedule Appointment")
    print("7. Exit")

    try:

        choice = int(input("Enter Your Choice: "))

        if choice == 1:
            register_patient()

        elif choice == 2:
            search_patient()

        elif choice == 3:
            book_appointment()

        elif choice == 4:
            view_appointments()

        elif choice == 5:
            cancel_appointment()

        elif choice == 6:
            reschedule_appointment()

        elif choice == 7:
            save_records()
            print("Thank You!")
            break

        else:
            print("Invalid Choice! Try Again.")

    except ValueError:
        print("Please Enter a Valid Choice!")