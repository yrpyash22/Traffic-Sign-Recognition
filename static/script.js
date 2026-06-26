// 🌙 Dark Mode Toggle
function toggleMode() {
    document.body.classList.toggle("dark-mode");
}

// ▶ Start Live Video Stream (EASY OPTION)
function startLiveVideo() {
    let img = document.getElementById("liveFeed");
    // Ye line app.py ke /video route se live stream connect karegi
    img.src = "/video"; 
    img.style.display = "block";
}

// ⏹ Stop Live Video Stream
function stopLiveVideo() {
    let img = document.getElementById("liveFeed");
    // Stream ko band karne ke liye src ko khali kar denge
    img.src = ""; 
    img.style.display = "none";
}

// 🖼 Upload Image Preview
function previewImage(event) {
    let preview = document.getElementById("preview");
    preview.src = URL.createObjectURL(event.target.files[0]);
    preview.style.display = "block";
}