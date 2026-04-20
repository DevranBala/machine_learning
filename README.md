# Library Management System (Advanced Java Implementation)

A comprehensive Library Management System built with Java, focusing on custom data structures and robust Object-Oriented Programming (OOP) principles. 

## 🛠 Technical Deep Dive

### 1. Custom Data Structures (Linked List)
Unlike standard library collections, this project implements a **manual Linked List** logic. 
- **`KitapNode.java`**: Acts as a custom data node containing book metadata and a pointer to the next element.
- **`KutuphaneListesi.java`**: Manages the head and tail pointers, handling dynamic memory allocation for book records.

### 2. OOP Concepts Applied
- **Encapsulation:** Hidden internal states of book objects, accessed only through controlled logic.
- **Modular Design:** Separation of concerns between the logic engine (`KutuphaneListesi`) and the presentation layer (`KutuphaneArayuz`).
- **Event-Driven Programming:** Leverages `ActionListener` for responsive user interactions.

## 🚀 Key Functionalities
- **Dynamic Inventory:** Add or delete books using unique ISBN identification.
- **Borrowing Logic:** A real-time status tracker for "Borrowed" vs "On Shelf" states.
- **Automated Reporting:** Instant text-area updates reflecting the current state of the entire library collection.
- **Input Validation:** Prevents logical errors such as duplicate entries or empty fields.

## 💻 Tech Stack
- **Language:** Java
- **UI Framework:** Java Swing / AWT
- **Pattern:** Model-View-Controller (MVC) inspired separation.
