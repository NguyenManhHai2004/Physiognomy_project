document.querySelector("form").addEventListener("submit", function(event) {
    var fileInput = document.querySelector("#file");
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