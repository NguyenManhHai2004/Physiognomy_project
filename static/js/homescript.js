// document.querySelector("form").addEventListener("submit", function(event) {
//     var fileInput = document.querySelector("#file");
//     if (!fileInput.files.length) {
//         alert("Please upload a face image.");
//         event.preventDefault();
//     } else {
//         document.getElementById('loading').style.visibility = 'visible';
//     }
// });

// window.onload = function() {
//     document.getElementById('loading').style.visibility = 'hidden';
// };

document.getElementById('imageInput').addEventListener('change', function(e) {
    const file = e.target.files[0];
    const preview = document.getElementById('imagePreview');
    
    if (file) {
        const reader = new FileReader();
        reader.onload = function(event) {
            const img = document.createElement('img');
            img.src = event.target.result;
            preview.innerHTML = ''; // Clear previous preview
            preview.appendChild(img);
        };
        reader.readAsDataURL(file);
    } else {
        preview.innerHTML = ''; // Clear preview if no file selected
    }
});

document.querySelector("form").addEventListener("submit", function(event) {
    var fileInput = document.querySelector("#imageInput");
    if (!fileInput.files.length) {
        alert("Please upload a face image.");
        event.preventDefault();
    } else {
        document.getElementById('loading').style.visibility = 'visible';
    }
});

window.onload = function() {
    document.getElementById('loading').style.visibility = 'hidden';
};